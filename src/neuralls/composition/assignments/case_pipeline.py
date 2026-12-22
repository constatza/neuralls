"""Full per-case pipeline: sequence the generate, train, compare and report stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.application.models import AssignmentResult
from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.comparison_batch import (
    ComparedMethod,
    run_loaded_comparison_batch,
)
from neuralls.composition.assignments.comparison_report import run_loaded_case_report
from neuralls.composition.assignments.training_batch import run_assignment_sweep
from neuralls.composition.generation.multi_generation import generate_batch
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.tracking.services import MLFLOW_TRACKING, TrackingServices
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.device import release_device_memory


@dataclass(frozen=True, slots=True)
class Compared:
    """A case's compare methods ran and its report was written.

    Attributes:
        methods: Each method that ran, with its result directory and outcome.
        report: The report directory.
    """

    methods: tuple[ComparedMethod, ...]
    report: Path


@dataclass(frozen=True, slots=True)
class NotCompared:
    """A case that plans no system: it only generates and trains."""


type CaseComparison = Compared | NotCompared
"""How a case pipeline's compare and report stages ended."""


def run_case_pipeline(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    *,
    timings: GenerationTimingStore,
    force_train: bool = False,
    tracking: TrackingServices = MLFLOW_TRACKING,
) -> tuple[list[AssignmentResult], CaseComparison]:
    """Run the full pipeline for one case config: generate, train, compare, then report.

    Sequences the exact same stage functions `neuralls generate`/`train`/`compare`/`report`
    call directly — `generate_batch()`, `run_assignment_sweep()`,
    `run_loaded_comparison_batch()` and `run_loaded_case_report()` — adding no stage logic
    of its own. Generation always rewrites every dataset; training keeps its dataset-hash
    reuse check, so a dataset whose content changed cascades into retraining exactly the
    affected assignments; comparison reruns every method and rewrites its result directory,
    and the report rewrites the report directory from those results. Comparison and report
    are skipped entirely when the case config declares no `[[comparisons]]`
    or `[[comparison_sweeps]]` — a case config may
    legitimately declare only `[[comparisons]]` with preconditioners inline
    in `comparison_baseline` (e.g. a POD method on a dataset directory,
    whose basis the comparison fits; POD needs no training stage).

    Args:
        case_config_path: Absolute path of a case config defining datasets, assignments,
            and (optionally) comparisons.
        settings: Runtime settings resolved by the caller.
        timings: Where generation keeps each dataset's timing.
        force_train: Retrain even where a matching training run exists.
        tracking: Source of the MLflow clients, lease managers and reuse lookups of training.

    Returns:
        The assignment results, empty when the case config declares no `[[assignments]]`,
        and how its compare and report stages ended.
    """
    cfg, config_dir = load_validated_case_config(case_config_path.path, settings)

    generate_batch(cfg, config_dir, settings, timings)

    assignment_results: list[AssignmentResult] = []
    if cfg.assignments:
        sweep_result = run_assignment_sweep(
            case_config_path,
            settings=settings,
            force=force_train,
            tracking=tracking,
        )
        assignment_results = sweep_result.results

    if not cfg.comparisons and not cfg.comparison_sweeps:
        return assignment_results, NotCompared()

    # Training and comparison run in this same process with no allocator
    # reset between them — a CUDA-heavy training sweep otherwise leaves the
    # caching allocator holding blocks that starve even the cheapest
    # comparison (e.g. the unpreconditioned baseline).
    release_device_memory()

    compared = run_loaded_comparison_batch(cfg, case_config_path, settings)
    report = run_loaded_case_report(cfg, case_config_path, settings)
    return assignment_results, Compared(compared, report)
