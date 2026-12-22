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
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import assert_never

from loguru import logger

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.assignment_subjects import case_notation
from neuralls.composition.assignments.comparison_batch import NoComparisonsError
from neuralls.composition.comparison.method_data_origin import dataset_id_of
from neuralls.composition.comparison.postprocessing.generation_share import generation_share
from neuralls.composition.comparison.postprocessing.group_reporting import report_all_levels
from neuralls.composition.comparison.postprocessing.ports import ReportSink
from neuralls.composition.comparison.postprocessing.report_inputs import (
    ReportInputs,
    report_inputs,
)
from neuralls.composition.comparison.postprocessing.system_figures import write_system_figures
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.split_pinning import require_pinned_split
from neuralls.composition.pipeline.report_inputs import (
    ReportedMethodInput,
    ReportTarget,
)
from neuralls.composition.pipeline.report_inputs import (
    report_inputs as report_stage_inputs,
)
from neuralls.domain.benchmarking.selection import ReferenceFailed
from neuralls.domain.solver.models.benchmark_events import SolveConverged
from neuralls.domain.solver.models.report_scope import System
from neuralls.domain.solver.models.split_record import DatasetSplitRecord, build_split_record
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import report_unit
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.report_metrics import method_metric_key
from neuralls.platform.reporting.report_sink import (
    FileReportSink,
    ReportedResult,
    ResultOutcomeKind,
)
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    ReadResult,
    ResultDirectory,
    read_result_directory,
    read_stored_benchmark,
)
from neuralls.platform.storage.dataset_readers import load_matrix_sample_index
from neuralls.platform.storage.generation_timing import FsGenerationTimingStore
from neuralls.shared.digest import content_digest
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import PreconditionerName, SystemId


@dataclass(frozen=True, slots=True)
class _ReadResults:
    """Every method's result directory as the report read it.

    Attributes:
        completed: The completed results, in method order.
        failed: The reference cause of each method whose result records a failure.
        listed: Every result read, completed or failed, as ``methods.toml`` lists it.
    """

    completed: tuple[ReadResult, ...]
    failed: dict[PreconditionerName, ReferenceFailed]
    listed: tuple[ReportedResult, ...]


def run_report_unit(
    unit: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
    *,
    checkout: CheckoutRoot,
    target: ReportTarget,
) -> Path:
    """Write the report of ``target`` from its methods' result directories; return its directory.

    A method without a result directory is left out with a warning; as the reference it is
    `ReferenceNotRun`. A method whose result records a failure draws no figure; as the
    reference it is `ReferenceFailed`.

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
    """
    inputs = report_stage_inputs(unit, config_dir, settings, checkout=checkout.path, target=target)
    results = _read_results(inputs.methods, checkout)
    stored = read_stored_benchmark(results.completed)
    report = unit.report
    reported = report_inputs(
        stored,
        [method.name for method in inputs.methods],
        results.failed,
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
            results.listed,
            split_records,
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
        sink.finalize()
    except BaseException:
        shutil.rmtree(report_dir, ignore_errors=True)
        raise
    return report_dir


def run_case_report(case_config_path: CaseConfigPath, settings: NeurallsSettings) -> Path:
    """Load a case config from disk and write its report; return the report directory.

    The disk edge of `run_loaded_case_report`.
    """
    case, _ = load_validated_case_config(case_config_path.path, settings)
    return run_loaded_case_report(case, case_config_path, settings)


def run_loaded_case_report(
    case: CaseConfig, case_config_path: CaseConfigPath, settings: NeurallsSettings
) -> Path:
    """Write the report of an already-loaded case config; return the report directory.

    The case is narrowed to its report unit in memory, so the report reads exactly what the
    ``report-*`` stage of the rendered pipeline reads.

    Raises:
        NoComparisonsError: The case plans no system.
        CheckoutNotFoundError: The case config is in no git checkout.
        Every error of `run_report_unit`.
    """
    if not case.comparisons and not case.comparison_sweeps:
        raise NoComparisonsError
    path = case_config_path.path
    return run_report_unit(
        report_unit(case),
        case_config_path.config_dir,
        settings,
        checkout=find_checkout_root(path),
        target=ReportTarget(path.parent.name, path.stem),
    )


def _read_results(methods: tuple[ReportedMethodInput, ...], checkout: CheckoutRoot) -> _ReadResults:
    """Read each method's result directory, charging each completed one its generation share."""
    timings = FsGenerationTimingStore(checkout)
    completed: list[ReadResult] = []
    failed: dict[PreconditionerName, ReferenceFailed] = {}
    listed: list[ReportedResult] = []
    for method in methods:
        directory = method.result
        if not directory.exists():
            # The result directory is named by the method, which has no presentation to render
            # without a result, so the path alone names it.
            logger.warning("No result at '{}': the report leaves its method out.", directory)
            continue
        path = PurePosixPath(method.result.relative_to(checkout.path).as_posix())
        digest = content_digest(method.result)
        match read_result_directory(ResultDirectory(method.result)):
            case MethodFailed(exception_type=exception_type, reason=reason):
                failed[method.name] = ReferenceFailed(f"{exception_type}: {reason}")
                listed.append(ReportedResult(method.name, path, digest, ResultOutcomeKind.FAILED))
            case CompletedResult() as result:
                generation = generation_share(method.origin, FS_SPLIT_STORE, timings)
                completed.append(ReadResult(result, path, digest, generation))
                listed.append(
                    ReportedResult(method.name, path, digest, ResultOutcomeKind.COMPLETED)
                )
            case unreachable:
                assert_never(unreachable)
    return _ReadResults(tuple(completed), failed, tuple(listed))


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
    with tempfile.TemporaryDirectory(prefix="neuralls-system-figures-") as tmp:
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
