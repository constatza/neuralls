"""The file report: every scope of a report as a directory of figures, cards, tables and metrics.

A report is written into one root directory, ``reports/<case>/<config>`` of the checkout. The
root is the scope of all matrix sets; each matrix set has the directory
``matrix_sets/<dataset>`` below it and each of its RHS types ``rhs_types/<recipe key>`` below
that. A scope's figures sit in its directory (method figures under ``method_figures/`` and
group figures under ``group_reports/``), its metrics in its ``metrics.toml``; a system has no
directory of its own: its figures sit under ``systems/<system key>/`` of its RHS type's
directory and its metrics are keyed ``system/<system key>/<metric>/<method>`` in that
directory's ``metrics.toml``. The root also holds ``figure_index.toml``, ``splits.toml`` and
``methods.toml``. Metric keys and directory names are MLflow-safe, so publishing maps the tree
onto runs one to one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

import tomli_w

from neuralls.domain.benchmarking.paired import (
    REFERENCE_METRIC,
    reference_among_methods,
    speed_ratio_summary,
)
from neuralls.domain.benchmarking.selection import NoReferenceConfigured
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.figure_scope import MethodScope
from neuralls.domain.solver.models.group_outcomes import (
    RecipeProfileReport,
    WorkloadMixtureReport,
)
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.report_scope import (
    AllMatrixSets,
    MatrixSet,
    MatrixSetRhsType,
    ReportScope,
    System,
    scope_of_label,
)
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.domain.solver.reporting.report_levels import ReportLevelName
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.reporting.benchmark_events import MethodBenchmarkArtifacts
from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.figure_metadata import (
    FigureMethod,
    FigureSlugs,
    MethodAggregationRule,
    MethodFigureMetadata,
    StagedFigure,
    TimingPolicy,
    method_source,
)
from neuralls.platform.reporting.figure_planning import figure_plans, plan_figure
from neuralls.platform.reporting.figure_recipes import history_variant
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.figure_summaries import figure_summaries
from neuralls.platform.reporting.figure_text import scope_label
from neuralls.platform.reporting.group_plots import GroupStyler, write_outcome_plots
from neuralls.platform.reporting.method_figures import METHOD_PLOTS, draw_method_figure
from neuralls.platform.reporting.method_outcome import OutcomeTable
from neuralls.platform.reporting.report_metrics import (
    comparison_metrics,
    convergence_metrics,
    sanitize_metric_key_segment,
)
from neuralls.platform.reporting.stored_benchmark import (
    ReadCompleted,
    ReadFailed,
    ReadOutcome,
    ResultMissing,
    StoredMethod,
)
from neuralls.shared.rhs_recipe import recipe_key
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import DatasetId, PreconditionerName, SystemId

ROOT_SCOPE_DIR: Final = PurePosixPath(".")
"""The directory of all matrix sets: the report's root."""

MATRIX_SETS_DIR: Final = "matrix_sets"
"""Directory holding one directory per matrix set."""

RHS_TYPES_DIR: Final = "rhs_types"
"""Directory of a matrix set holding one directory per RHS type."""

METHOD_FIGURE_DIR: Final = "method_figures"
"""Root directory holding every method's convergence figures."""

GROUP_REPORT_DIR: Final = "group_reports"
"""Directory of a scope holding its group figures, cards and tables."""

SYSTEM_DIR: Final = "systems"
"""Directory of an RHS type holding one subdirectory of figures per system."""

SYSTEM_METRIC_PREFIX: Final = "system"
"""First segment of every per-system metric key of an RHS type."""

METRICS_FILE: Final = "metrics.toml"
"""A scope's metrics, one key per metric."""

METHODS_FILE: Final = "methods.toml"
"""The result each method of the report was read from."""

REPORTS_DIRNAME: Final = "reports"
"""The checkout directory every case config's report directory lies under."""


def report_location(case: str, config: str) -> PurePosixPath:
    """``reports/<case>/<config>``, relative to the checkout root.

    Args:
        case: The case directory's name.
        config: The case config file's stem.
    """
    return PurePosixPath(REPORTS_DIRNAME, case, config)


class UnknownStoredMethodError(LookupError):
    """A figure names a method the report has no completed result for."""


class ReportFinalizedError(RuntimeError):
    """A report was written to, or finalized, after its figure index was written."""


MISSING_OUTCOME: Final = "missing"
"""What ``methods.toml`` states for a method that has no result directory."""


def methods_payload(reads: Sequence[ReadOutcome]) -> dict[str, dict[str, dict[str, str]]]:
    """``methods.toml`` as TOML-ready data: each method's result path, digest and outcome.

    A method without a result directory is listed with its path and the ``missing`` outcome.
    """
    return {"methods": {str(read.method): _method_entry(read) for read in reads}}


def _method_entry(read: ReadOutcome) -> dict[str, str]:
    match read:
        case ReadCompleted(path=path, digest=digest):
            return {
                "path": path.as_posix(),
                "digest": digest,
                "outcome": OutcomeTable.COMPLETED.value,
            }
        case ReadFailed(path=path, digest=digest):
            return {"path": path.as_posix(), "digest": digest, "outcome": OutcomeTable.FAILED.value}
        case ResultMissing(path=path):
            return {"path": path.as_posix(), "outcome": MISSING_OUTCOME}
        case unreachable:
            assert_never(unreachable)


def system_key(scope: System) -> str:
    """The segment naming ``scope`` in its RHS type's directory and metric keys.

    It is the planned system id, unique per comparison; (matrix, RHS ordinal) is not, since
    two entries on one dataset and RHS recipe may differ only in seed, method or selection.
    The id comes from user config, so it is made safe and a ``/`` adds no level.
    """
    return sanitize_metric_key_segment(scope.system_id)


def scope_directory(scope: ReportScope) -> PurePosixPath:
    """The directory of ``scope``, relative to the report root."""
    match scope:
        case AllMatrixSets():
            return ROOT_SCOPE_DIR
        case MatrixSet(dataset=dataset):
            return PurePosixPath(MATRIX_SETS_DIR, sanitize_metric_key_segment(dataset))
        case MatrixSetRhsType(dataset=dataset, recipe=recipe):
            return (
                scope_directory(MatrixSet(dataset))
                / RHS_TYPES_DIR
                / (sanitize_metric_key_segment(recipe_key(recipe)))
            )
        case unreachable:
            assert_never(unreachable)


class ScopeKeyCollisionError(ValueError):
    """Two scopes or systems of one report sanitize to the same directory or metric key.

    Attributes:
        key: The shared directory or key.
        first: The scope or system id that took it first.
        second: The one that collided with it.
    """

    def __init__(self, key: str, first: object, second: object) -> None:
        self.key = key
        self.first = first
        self.second = second
        super().__init__(f"{first!r} and {second!r} share the report key {key!r}")


@dataclass(frozen=True, slots=True)
class FinalizedReport:
    """A report whose figure index was written; it accepts no further figures."""


@dataclass(slots=True)
class OpenReport:
    """A report still accepting scopes: what it draws from and what it has written so far."""

    recorder: FigureRecorder
    notation: NotationPolicy
    figure_style: FigureStyleConfig
    methods: Sequence[StoredMethod]
    results: Sequence[ReadOutcome]
    split_records: Sequence[DatasetSplitRecord]
    slugs: FigureSlugs = field(default_factory=FigureSlugs)
    _metrics: dict[PurePosixPath, dict[str, float]] = field(default_factory=dict)
    _scopes: dict[PurePosixPath, ReportScope] = field(default_factory=dict)
    _system_keys: dict[tuple[PurePosixPath, str], SystemId] = field(default_factory=dict)

    def _directory_of(self, scope: ReportScope) -> PurePosixPath:
        directory = scope_directory(scope)
        owner = self._scopes.setdefault(directory, scope)
        if owner != scope:
            raise ScopeKeyCollisionError(directory.as_posix(), owner, scope)
        return directory

    def _log_metrics(self, directory: PurePosixPath, metrics: Mapping[str, float]) -> None:
        self._metrics.setdefault(directory, {}).update(metrics)

    def _stored(self, name: PreconditionerName) -> StoredMethod:
        found = next((method for method in self.methods if method.name == name), None)
        if found is None:
            raise UnknownStoredMethodError(f"no completed result for method {name}")
        return found

    def register_method_figures(self, *, datasets: Mapping[DatasetId, DatasetPresentation]) -> None:
        """Draw each method's convergence histories from its stored table into the root."""
        for method in self.methods:
            self._register_method(method, datasets)

    def _register_method(
        self, method: StoredMethod, datasets: Mapping[DatasetId, DatasetPresentation]
    ) -> None:
        tags = tuple(system.tag for system in method.systems)
        dataset_ids = tuple(dict.fromkeys(tag.dataset for tag in tags))
        recipes = tuple(dict.fromkeys(tag.recipe for tag in tags))
        counts = tuple(sum(tag.recipe == recipe for tag in tags) for recipe in recipes)
        contexts = tuple(dict.fromkeys(system.solver for system in method.systems))
        scope = MethodScope(method.presentation.prepared.detailed)
        method_slug = self.slugs.slug(f"method:{method.name}", scope_label(scope, self.notation))
        n_matrices = len({(tag.dataset, tag.matrix_id) for tag in tags})
        recipe_weights = tuple(count / len(tags) for count in counts)
        artifacts = MethodBenchmarkArtifacts()
        figure_method = FigureMethod(method.name, scope.method, method.config_digest)
        directory = ROOT_SCOPE_DIR / METHOD_FIGURE_DIR
        figures_dir = self.recorder.directory(directory)
        for kind in METHOD_PLOTS:
            variant = history_variant(kind)
            metadata = MethodFigureMetadata(
                kind=kind,
                metric_definition=variant.metric_definition,
                report_level=ReportLevelName.METHOD,
                scope=scope,
                dataset_ids=dataset_ids,
                recipes=recipes,
                n_matrices=n_matrices,
                n_planned_rhs=len(tags),
                reference_selection=NoReferenceConfigured(),
                timing_policy=TimingPolicy.DIAGNOSTIC_EXCLUDED_FROM_ONLINE,
                methods=(figure_method,),
                sources=(
                    method_source(
                        method.name, method.source, artifacts.convergence, artifacts.solve_attempts
                    ),
                ),
                recipe_counts=counts,
                aggregation_rule=MethodAggregationRule.PER_ATTEMPTED_RHS,
                recipe_weights=recipe_weights,
                solver_contexts=contexts,
            )
            plan = plan_figure(variant, metadata, slug=method_slug)
            self.recorder.check_free(directory, [plan.stem])
            target = FigureTarget(figures_dir, plan.stem)
            draw_method_figure(
                target,
                kind,
                method,
                self.notation,
                datasets,
                show_titles=self.figure_style.show_titles,
            )
            self.recorder.record(directory, StagedFigure(plan, target))

    def report(
        self,
        outcome: RecipeProfileReport | WorkloadMixtureReport,
        *,
        presentation: GroupPresentation,
    ) -> None:
        """Write explicit counts and the supported failure-aware plots into the group's scope.

        Counts, success rate and iteration statistics are written only for a class (one matrix
        set and RHS type): pooled over a mixture they would depend on its arbitrary weights.
        """
        scope_dir = self._directory_of(scope_of_label(outcome.label))
        if isinstance(outcome, RecipeProfileReport):
            metrics = convergence_metrics(outcome.convergence)
            reference = reference_among_methods(outcome.observations, outcome.reference_selection)
            if reference is not None:
                metrics |= comparison_metrics(
                    speed_ratio_summary(outcome.observations, reference, REFERENCE_METRIC)
                )
            self._log_metrics(scope_dir, metrics)
        file_key = self.slugs.slug(
            f"group:{outcome.group_id}", scope_label(presentation.scope, self.notation)
        )
        stored = {name: self._stored(name) for name in presentation.methods}
        plans = figure_plans(outcome, presentation, file_key, stored)
        directory = scope_dir / GROUP_REPORT_DIR
        self.recorder.check_free(directory, [plan.stem for plan in plans])
        figures = write_outcome_plots(
            outcome,
            figure_summaries(outcome, {name: method.offline for name, method in stored.items()}),
            GroupStyler(presentation, self.notation, self.figure_style),
            self.recorder.directory(directory),
            plans,
        )
        for figure in figures:
            self.recorder.record(directory, figure)

    def report_system(
        self, scope: System, metrics: Mapping[str, float], figures: Sequence[StagedFigure]
    ) -> None:
        """Write one system's per-method metrics and figures, with their cards, into its RHS type.

        A system has no directory: its metrics are keyed ``system/<system_key>/<metric>/<method>``
        and its figures sit in ``systems/<system_key>/`` of its RHS type's directory.
        """
        rhs_dir = self._directory_of(scope.rhs_type)
        key = system_key(scope)
        owner = self._system_keys.setdefault((rhs_dir, key), scope.system_id)
        if owner != scope.system_id:
            raise ScopeKeyCollisionError(key, owner, scope.system_id)
        directory = rhs_dir / SYSTEM_DIR / key
        self.recorder.check_free(directory, [staged.plan.stem for staged in figures])
        self._log_metrics(
            rhs_dir,
            {f"{SYSTEM_METRIC_PREFIX}/{key}/{name}": value for name, value in metrics.items()},
        )
        for staged in figures:
            self.recorder.record(directory, staged)

    def finalize(self) -> FinalizedReport:
        """Write each scope's metrics, the methods file, the split records and the figure index."""
        for directory, metrics in self._metrics.items():
            path = self.recorder.directory(directory) / METRICS_FILE
            path.write_bytes(tomli_w.dumps(dict(sorted(metrics.items()))).encode("utf-8"))
        methods_path = self.recorder.directory(ROOT_SCOPE_DIR) / METHODS_FILE
        methods_path.write_bytes(tomli_w.dumps(methods_payload(self.results)).encode("utf-8"))
        self.recorder.write_index(self.split_records)
        return FinalizedReport()


@dataclass(slots=True)
class FileReportSink:
    """The ``ReportSink`` adapter that writes a report into its root directory until finalized.

    ``notation`` is the case's symbol policy and ``figure_style`` its figure layout.
    ``methods`` are the completed methods every figure is computed from, and ``results`` every
    method's result as ``methods.toml`` lists it. ``machine`` is the machine every method was
    timed on, cited in every figure card; ``split_records`` are the datasets' pinned splits,
    written beside the index. Figures drawn outside ``root`` (a system's, drawn by the caller)
    are copied in.
    """

    root: Path
    notation: NotationPolicy
    machine: MachineEnvironment
    methods: Sequence[StoredMethod]
    results: Sequence[ReadOutcome]
    split_records: Sequence[DatasetSplitRecord]
    figure_style: FigureStyleConfig = field(default_factory=FigureStyleConfig)
    _state: OpenReport | FinalizedReport = field(init=False)

    def __post_init__(self) -> None:
        """Open the report: nothing is written yet."""
        self._state = OpenReport(
            FigureRecorder(self.root, self.notation, self.machine),
            self.notation,
            self.figure_style,
            self.methods,
            self.results,
            self.split_records,
        )

    def _open(self) -> OpenReport:
        match self._state:
            case OpenReport() as open_report:
                return open_report
            case FinalizedReport():
                raise ReportFinalizedError("cannot write to a finalized report")
            case unreachable:
                assert_never(unreachable)

    def register_method_figures(self, *, datasets: Mapping[DatasetId, DatasetPresentation]) -> None:
        """Draw each method's convergence histories from its stored table into the root."""
        self._open().register_method_figures(datasets=datasets)

    def report(
        self,
        outcome: RecipeProfileReport | WorkloadMixtureReport,
        *,
        presentation: GroupPresentation,
    ) -> None:
        """Write explicit counts and the supported failure-aware plots into the group's scope."""
        self._open().report(outcome, presentation=presentation)

    def report_system(
        self, scope: System, metrics: Mapping[str, float], figures: Sequence[StagedFigure]
    ) -> None:
        """Write one system's per-method metrics and figures into its RHS type's directory."""
        self._open().report_system(scope, metrics, figures)

    def finalize(self) -> None:
        """Write the figure index; the report accepts nothing afterwards."""
        self._state = self._open().finalize()
