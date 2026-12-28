"""A report while it is written: each scope's figures, cards and metrics, then the root's files.

`report_layout.py` says which directory each goes into.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import assert_never

import polars as pl
import tomli_w

from neuralls.domain.benchmarking.paired import (
    REFERENCE_METRIC,
    reference_among_methods,
    speed_ratio_summary,
)
from neuralls.domain.benchmarking.selection import NoReferenceConfigured
from neuralls.domain.presentation.methods import MissingMethodPresentationError
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.titles import ComparisonScopePresentation, session_title
from neuralls.domain.solver.models.figure_scope import (
    AllDatasetsScope,
    DatasetScope,
    MethodScope,
    RecipeScope,
)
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
    parent_scope,
    scope_of_label,
)
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.domain.solver.reporting.report_levels import ReportLevelName
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.reporting.benchmark_events import MethodBenchmarkArtifacts
from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.figure_index import TableIndexEntry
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
from neuralls.platform.reporting.methods_file import METHODS_FILE, methods_payload
from neuralls.platform.reporting.metrics_file import METRICS_FILE, write_metrics_file
from neuralls.platform.reporting.report_layout import (
    GROUP_REPORT_DIR,
    METHOD_FIGURE_DIR,
    ROOT_SCOPE_DIR,
    SYSTEM_DIR,
    SYSTEM_METRIC_PREFIX,
    scope_directory,
    system_key,
)
from neuralls.platform.reporting.report_metrics import (
    comparison_metrics,
    convergence_metrics,
)
from neuralls.platform.reporting.run_names_file import RUN_NAMES_FILE, RunNames, write_run_names
from neuralls.platform.reporting.stored_benchmark import (
    ReadFailed,
    ReadOutcome,
    StoredMethod,
)
from neuralls.platform.reporting.systems_table import (
    SYSTEMS_FILE,
    SYSTEMS_TABLE_KIND,
    write_systems_table,
)
from neuralls.platform.reporting.table_identity import group_identity, method_fact_columns
from neuralls.platform.tracking.run_names import render_method_label, render_session_title
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import DatasetId, PreconditionerName, SystemId


class UnknownStoredMethodError(LookupError):
    """A figure names a method the report has no completed result for."""


def scope_run_name(
    scope: ReportScope, notation: NotationPolicy, datasets: Mapping[DatasetId, DatasetPresentation]
) -> str:
    """The scientific text naming the published run of ``scope``."""

    def presented(dataset: DatasetId) -> DatasetPresentation:
        found = datasets.get(dataset)
        if found is None:
            raise MissingMethodPresentationError(str(dataset))
        return found

    match scope:
        case AllMatrixSets():
            return scope_label(AllDatasetsScope(), notation)
        case MatrixSet(dataset=dataset):
            return scope_label(DatasetScope(presented(dataset)), notation)
        case MatrixSetRhsType(dataset=dataset, recipe=recipe):
            return scope_label(RecipeScope(presented(dataset), recipe), notation)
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
    datasets: Mapping[DatasetId, DatasetPresentation]
    slugs: FigureSlugs = field(default_factory=FigureSlugs)
    _metrics: dict[PurePosixPath, dict[str, float]] = field(default_factory=dict)
    _scopes: dict[PurePosixPath, ReportScope] = field(default_factory=dict)
    _system_keys: dict[tuple[PurePosixPath, str], SystemId] = field(default_factory=dict)
    _root_tables: list[TableIndexEntry] = field(default_factory=list)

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
        identity = group_identity(
            outcome.label,
            {name: method.prepared.configured for name, method in presentation.methods.items()},
            outcome.observations,
        )
        plans = figure_plans(outcome, presentation, file_key, stored)
        directory = scope_dir / GROUP_REPORT_DIR
        self.recorder.check_free(directory, [plan.stem for plan in plans])
        figures = write_outcome_plots(
            outcome,
            figure_summaries(outcome, {name: method.offline for name, method in stored.items()}),
            GroupStyler(presentation, self.notation, self.figure_style),
            self.recorder.directory(directory),
            plans,
            identity,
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

    def write_systems(self, systems: pl.DataFrame) -> None:
        """Write the systems view ``systems`` of the completed methods, with their facts, at the root."""
        root = self.recorder.directory(ROOT_SCOPE_DIR)
        facts = method_fact_columns(
            {method.name: method.presentation.prepared.configured for method in self.methods}
        )
        columns = write_systems_table(root / SYSTEMS_FILE, systems, facts)
        self._root_tables.append(TableIndexEntry(SYSTEMS_FILE, SYSTEMS_TABLE_KIND, columns))

    def finalize(self) -> FinalizedReport:
        """Write each scope's metrics, the methods file, the run names, the split records and the index."""
        for directory, metrics in self._metrics.items():
            write_metrics_file(self.recorder.directory(directory) / METRICS_FILE, metrics)
        root = self.recorder.directory(ROOT_SCOPE_DIR)
        (root / METHODS_FILE).write_bytes(
            tomli_w.dumps(methods_payload(self.recorder.machine, self.results)).encode("utf-8")
        )
        write_run_names(root / RUN_NAMES_FILE, self._run_names())
        self.recorder.write_index(self.split_records, self._root_tables)
        return FinalizedReport()

    def _run_names(self) -> RunNames:
        """The session title, the run name of each completed or failed method and of every scope below the root.

        A failed method is named by the presentation the report described it with, so its
        run reads like every other method's.
        """
        scopes: dict[ReportScope, str] = {}
        for scope in self._scopes.values():
            current: ReportScope | None = scope
            while current is not None and not isinstance(current, AllMatrixSets):
                scopes.setdefault(current, scope_run_name(current, self.notation, self.datasets))
                current = parent_scope(current)
        title = session_title([ComparisonScopePresentation(d) for d in self.datasets.values()])
        prepared = {
            **{method.name: method.presentation.prepared for method in self.methods},
            **{
                read.method: read.presentation
                for read in self.results
                if isinstance(read, ReadFailed)
            },
        }
        return RunNames(
            session=render_session_title(title, self.notation),
            methods={
                name: render_method_label(presentation.compact, self.notation)
                for name, presentation in prepared.items()
            },
            scopes=dict(sorted(scopes.items(), key=lambda item: scope_directory(item[0]).parts)),
        )
