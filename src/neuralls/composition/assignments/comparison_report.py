"""Report workflow: read a case config's result directories back and write its report directory.

Never solves, times or touches a tracking store. Each method's result directory
(``results/<case>/<config>/<method>``) is read and checked against the others, its offline cost
completed with the share of its fit dataset's generation, and the figures, cards, tables and
metrics of every report level written into ``reports/<case>/<config>``, which is emptied first
and removed again when the report fails, so it never holds a partial report.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import assert_never

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.assignment_subjects import case_notation
from neuralls.composition.assignments.comparison_batch import NoComparisonsError
from neuralls.composition.assignments.presentation_preflight import describe_method
from neuralls.composition.assignments.report_inputs import (
    ReportedMethodInput,
    ReportTarget,
)
from neuralls.composition.assignments.report_inputs import ReportInputs as ReportStageInputs
from neuralls.composition.assignments.report_inputs import (
    report_inputs as report_stage_inputs,
)
from neuralls.composition.comparison.postprocessing.generation_share import generation_share
from neuralls.composition.comparison.postprocessing.group_reporting import report_all_levels
from neuralls.composition.comparison.postprocessing.ports import ReportSink
from neuralls.composition.comparison.postprocessing.report_inputs import (
    ReportInputs,
    report_inputs,
)
from neuralls.composition.comparison.postprocessing.system_figures import write_system_figures
from neuralls.composition.comparison.trained_methods import RunnableMethod
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.split_pinning import require_pinned_split
from neuralls.composition.preconditioners.default_services import FS_FIT_DATA
from neuralls.domain.benchmarking.selection import ReferenceFailed
from neuralls.domain.pipeline.stage import StageName
from neuralls.domain.presentation.methods import (
    MethodPresentationCandidate,
    PreparedMethodPresentation,
)
from neuralls.domain.presentation.planner import prepare_alone
from neuralls.domain.solver.models.benchmark_events import SolveConverged
from neuralls.domain.solver.models.report_scope import System
from neuralls.domain.solver.models.split_record import DatasetSplitRecord, build_split_record
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import report_unit
from neuralls.platform.reporting.benchmark_events import method_config_digest
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.report_metrics import method_metric_key
from neuralls.platform.reporting.report_sink import FileReportSink
from neuralls.platform.reporting.result_directory import read_result_datasets
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    ReadCompleted,
    ReadFailed,
    ReadOutcome,
    ResultDirectory,
    ResultMissing,
    read_result_directory,
    read_stored_benchmark,
)
from neuralls.platform.storage.dataset_hold import DatasetHold, hold_datasets
from neuralls.platform.storage.dataset_readers import load_matrix_sample_index
from neuralls.platform.storage.generation_timing import read_dataset_timing
from neuralls.platform.storage.manifest import DatasetVersion, dataset_id_of
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.shared.device import ResourceUsage
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import DatasetId, PreconditionerName, SystemId

SYSTEM_FIGURES_TEMP_PREFIX = "neuralls-system-figures-"
"""Prefix of the temporary directory system figures are drawn in before the sink stages them."""


class StaleResultError(ValueError):
    """A stored result that is not the current case's method: its compare stage is out of date.

    Attributes:
        directory: The result directory.
        method: The method the current case declares there.
        recorded: The method name and configuration digest the result records.
        expected: The method name and configuration digest the current case gives.
        compare_stage: The stage whose rerun replaces the result.
    """

    def __init__(
        self,
        directory: Path,
        method: PreconditionerName,
        recorded: tuple[PreconditionerName, Digest | None],
        expected: tuple[PreconditionerName, Digest],
        compare_stage: StageName,
    ) -> None:
        self.directory = directory
        self.method = method
        self.recorded = recorded
        self.expected = expected
        self.compare_stage = compare_stage
        super().__init__(
            f"result '{directory}' records {recorded}, but the case's method '{method}' is "
            f"{expected}; run it again with `{compare_stage.forced_rerun()}`"
        )


class StaleResultDataError(ValueError):
    """A stored result made from other data than the case's datasets hold now.

    Attributes:
        directory: The result directory.
        method: The method the current case declares there.
        datasets: Each dataset the result records with contents that are not the current ones.
        compare_stage: The stage whose forced rerun replaces the result.
    """

    def __init__(
        self,
        directory: Path,
        method: PreconditionerName,
        datasets: tuple[DatasetVersion, ...],
        compare_stage: StageName,
    ) -> None:
        self.directory = directory
        self.method = method
        self.datasets = datasets
        self.compare_stage = compare_stage
        names = ", ".join(f"'{version.dataset}'" for version in datasets)
        super().__init__(
            f"result '{directory}' was made from other data or another split of {names} than "
            f"now; run it again with `{compare_stage.forced_rerun()}`"
        )


@dataclass(frozen=True, slots=True)
class _ResolvedTimings:
    """The generation timings the report stage declared, keyed by fit dataset."""

    paths: Mapping[DatasetId, Path]

    def read(self, dataset: DatasetId) -> ResourceUsage:
        return read_dataset_timing(self.paths[dataset])


def run_report_unit(
    unit: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
    *,
    checkout: CheckoutRoot,
    target: ReportTarget,
) -> Path:
    """Write the report of ``target`` from its methods' result directories; return its directory.

    A method without a result directory draws no figure and is listed as missing; as the
    reference it is `ReferenceNotRun`. A method whose result records a failure draws no
    figure; as the reference it is `ReferenceFailed`.

    Args:
        unit: The report unit (`report_unit`).
        config_dir: Directory the unit's registry paths resolve relative to.
        settings: Runtime settings.
        checkout: The checkout holding the result directories, the timings and the report.
        target: The case config reported.

    Raises:
        NoCompletedMethodError: No method completed.
        PlannedSystemsMismatchError: Two methods planned different systems.
        MachineMismatchError: Two methods were timed on different machines.
        ReferenceNotAMethodError: The configured reference is none of the case's methods.
        ConfigDigestMismatchError: A result's stored configuration is not the one it ran.
        IncompleteResultError: A result directory has no ``outcome.toml``.
        StaleResultError: A result is of another method or configuration than the case's.
        StaleResultDataError: A result was made from a dataset that was generated again since.
        StaleFitRecordError: A trained model's fit record is not of its current dataset.
        Every error of `hold_datasets`: another process is generating a dataset, or its last
            generation did not finish.
        DatasetChangedError: A dataset was generated again while the report was written.
    """
    inputs = report_stage_inputs(unit, config_dir, settings, checkout=checkout.path, target=target)
    with hold_datasets(inputs.dataset_dirs) as hold:
        return _report_held(unit, inputs, hold, checkout=checkout, target=target)


def _report_held(
    unit: CaseConfig,
    inputs: ReportStageInputs,
    hold: DatasetHold,
    *,
    checkout: CheckoutRoot,
    target: ReportTarget,
) -> Path:
    """`run_report_unit` while its datasets are held.

    The figure index, which completes the report, is written only if none of them changed.
    """
    reads = _read_results(inputs, checkout, target, frozenset(hold.versions()))
    stored = read_stored_benchmark(reads)
    report = unit.report
    reported = report_inputs(
        stored,
        [read.method for read in reads],
        _reference_failures(reads),
        report.reference_preconditioner,
    )
    split_records = tuple(_split_record(directory) for directory in inputs.dataset_dirs)
    notation = case_notation(unit)
    report_dir = checkout.path.joinpath(*target.report.path.parts)
    if report_dir.exists():
        shutil.rmtree(report_dir)
    try:
        sink = FileReportSink(
            report_dir,
            notation,
            stored.machine,
            stored.methods,
            reads,
            split_records,
            reported.datasets,
            report.figure_style,
        )
        sink.register_method_figures(datasets=reported.datasets)
        report_all_levels(
            reported.methods,
            sink,
            observations=reported.observations,
            datasets=reported.datasets,
            notation=notation,
            reference_selection=reported.references,
            contexts_by_system=reported.solver_contexts,
        )
        _report_systems(sink, reported, notation, report.figure_style)
        hold.require_all_unchanged()
        sink.finalize()
    except BaseException:
        shutil.rmtree(report_dir, ignore_errors=True)
        raise
    return report_dir


def run_case_report(case_config_path: CaseConfigPath, settings: NeurallsSettings) -> Path:
    """Load a case config from disk and write its report; return the report directory.

    The case is narrowed to its report unit in memory, so the report reads exactly what the
    ``report-*`` stage of the rendered pipeline reads.

    Raises:
        NoComparisonsError: The case plans no system.
        CheckoutNotFoundError: The case config is in no git checkout.
        Every error of `run_report_unit`.
    """
    case, _ = load_validated_case_config(case_config_path.path, settings)
    if not case.comparisons and not case.comparison_sweeps:
        raise NoComparisonsError
    path = case_config_path.path
    return run_report_unit(
        report_unit(case),
        case_config_path.config_dir,
        settings,
        checkout=find_checkout_root(path),
        target=ReportTarget(case_config_path.key),
    )


def _read_results(
    inputs: ReportStageInputs,
    checkout: CheckoutRoot,
    target: ReportTarget,
    current: frozenset[DatasetVersion],
) -> tuple[ReadOutcome, ...]:
    """Read each method's result directory, charging each completed one its generation share.

    ``current`` is the contents of every dataset of the report.

    Raises:
        StaleResultError: A result is of another method or configuration than the case's.
        StaleResultDataError: A result was made from contents that are not in ``current``.
    """
    timings = _ResolvedTimings(
        {dataset_id_of(directory): path for directory, path in inputs.fit_timings.items()}
    )
    return tuple(_read_one(method, checkout, target, timings, current) for method in inputs.methods)


def _read_one(
    method: ReportedMethodInput,
    checkout: CheckoutRoot,
    target: ReportTarget,
    timings: _ResolvedTimings,
    current: frozenset[DatasetVersion],
) -> ReadOutcome:
    path = PurePosixPath(method.result.relative_to(checkout.path).as_posix())
    if not method.result.exists():
        return ResultMissing(method.name, path)
    digest = content_digest(method.result)
    runnable = method.resolved()
    expected = (method.name, method_config_digest(runnable.identity()))
    match read_result_directory(ResultDirectory(method.result)):
        case MethodFailed(context=context) as failure:
            if context.method != method.name:
                raise StaleResultError(
                    method.result,
                    method.name,
                    (context.method, None),
                    expected,
                    target.compare_stage(method.name),
                )
            _require_current_data(method, target, current)
            return ReadFailed(failure, path, digest, _presentation_alone(method.name, runnable))
        case CompletedResult() as result:
            recorded = (result.method.name, result.method.config_digest)
            if recorded != expected:
                raise StaleResultError(
                    method.result,
                    method.name,
                    recorded,
                    expected,
                    target.compare_stage(method.name),
                )
            _require_current_data(method, target, current)
            generation = generation_share(runnable.origin, FS_SPLIT_STORE, timings)
            return ReadCompleted(result, path, digest, generation)
        case unreachable:
            assert_never(unreachable)


def _require_current_data(
    method: ReportedMethodInput, target: ReportTarget, current: frozenset[DatasetVersion]
) -> None:
    """Fail unless every dataset the method's result was made from still has those contents.

    Raises:
        StaleResultDataError: Naming each dataset that does not.
    """
    outdated = tuple(
        version for version in read_result_datasets(method.result) if version not in current
    )
    if outdated:
        raise StaleResultDataError(
            method.result, method.name, outdated, target.compare_stage(method.name)
        )


def _presentation_alone(
    name: PreconditionerName, method: RunnableMethod
) -> PreparedMethodPresentation:
    """The method as its compare unit, which runs it alone, presents it.

    Raises:
        MissingDatasetProvenanceError: Its fit or training dataset was written without provenance.
        StageInputsStale: Its fit or training dataset has no pinned split.
    """
    configured = describe_method(
        method.config,
        method.origin,
        load_dataset_presentation,
        FS_SPLIT_STORE,
        fit_data=FS_FIT_DATA,
    )
    return prepare_alone(MethodPresentationCandidate(name, configured))


def _reference_failures(reads: Sequence[ReadOutcome]) -> dict[PreconditionerName, ReferenceFailed]:
    """Each method whose result records a failure, as a reference cause."""
    return {
        read.method: ReferenceFailed(read.failure.exception_type, read.failure.reason)
        for read in reads
        if isinstance(read, ReadFailed)
    }


def _split_record(dataset_dir: Path) -> DatasetSplitRecord:
    """What the pinned split of the dataset at ``dataset_dir`` holds out, matrix by matrix.

    Raises:
        StageInputsStale: The dataset has no pinned split.
        ValueError: The split puts a row, or a matrix of a multi-matrix dataset, in both the
            fit and the test folds.
    """
    split = require_pinned_split(dataset_dir, FS_SPLIT_STORE)
    return build_split_record(
        dataset_id_of(dataset_dir),
        content_digest(FS_SPLIT_STORE.require(dataset_dir)),
        train=split.train,
        validation=split.validation,
        test=split.test,
        matrix_sample_index=load_matrix_sample_index(dataset_dir),
    )


def _report_systems(
    sink: ReportSink,
    inputs: ReportInputs,
    notation: NotationPolicy,
    figure_style: FigureStyleConfig,
) -> None:
    """Record every system's per-method metrics and convergence figures inside its RHS type's scope."""
    methods = inputs.methods
    attempts = [attempt for method in methods for attempt in method.solve_attempts]
    metrics_by_system: dict[SystemId, dict[str, float]] = {}
    for attempt in attempts:
        metrics = metrics_by_system.setdefault(attempt.system_id, {})
        metrics[method_metric_key("iterations", str(attempt.method))] = float(
            attempt.outcome.iterations
        )
        metrics[method_metric_key("solve_s", str(attempt.method))] = attempt.solve_s
        metrics[method_metric_key("converged", str(attempt.method))] = float(
            isinstance(attempt.outcome, SolveConverged)
        )
    with tempfile.TemporaryDirectory(prefix=SYSTEM_FIGURES_TEMP_PREFIX) as tmp:
        figures = write_system_figures(
            methods,
            inputs.convergence,
            datasets=inputs.datasets,
            references=inputs.references,
            solver_contexts=inputs.solver_contexts,
            notation=notation,
            show_titles=figure_style.show_titles,
            root=Path(tmp),
        )
        tags = {tag.system_id: tag for method in methods for tag in method.planned}
        for system_id, tag in tags.items():
            sink.report_system(
                System(tag.dataset, tag.recipe, tag.matrix_id, tag.rhs_ordinal, system_id),
                metrics_by_system.get(system_id, {}),
                [figure.staged for figure in figures if figure.tag.system_id == system_id],
            )
