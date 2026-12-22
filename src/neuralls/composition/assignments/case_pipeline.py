"""Full per-case pipeline: sequence the generate, train, and compare stages."""

from __future__ import annotations

from neuralls.application.models import AssignmentResult
from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.comparison_batch import (
    ComparedMethod,
    run_loaded_comparison_batch,
)
from neuralls.composition.assignments.training_batch import run_assignment_sweep
from neuralls.composition.generation.multi_generation import generate_batch
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.tracking.services import MLFLOW_TRACKING, TrackingServices
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.device import release_device_memory


def run_case_pipeline(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    *,
    timings: GenerationTimingStore,
    force_train: bool = False,
    tracking: TrackingServices = MLFLOW_TRACKING,
) -> tuple[list[AssignmentResult], tuple[ComparedMethod, ...]]:
    """Run the full pipeline for one case config: generate, train, then compare.

    Sequences the exact same three stage functions `neuralls generate`/`train`/
    `compare` call directly — `generate_batch()`, `run_assignment_sweep()`, and
    `run_loaded_comparison_batch()` — adding no stage logic of its own. Generation
    always rewrites every dataset; training keeps its dataset-hash reuse check, so a
    dataset whose content changed cascades into retraining exactly the affected
    assignments; comparison reruns every method and rewrites its result directory.
    Comparison is skipped entirely when the case config declares no `[[comparisons]]`
    or `[[comparison_sweeps]]` — a case config may
    legitimately declare only `[[comparisons]]` with preconditioners inline
    in `comparison_baseline` (e.g. a POD method on a dataset directory,
    whose basis the comparison fits; POD needs no training stage).

    Args:
        case_config_path: Absolute path of a case config defining datasets, assignments,
            and (optionally) comparisons.
        settings: Runtime settings resolved by the caller.
        timings: Where generation keeps each dataset's timing and the comparison reads it.
        force_train: Retrain even where a matching training run exists.
        tracking: Source of the MLflow clients, lease managers and reuse lookups of training.

    Returns:
        Tuple of (assignment results, compared methods). Each is empty when the case
        config declares no `[[assignments]]` / comparisons respectively.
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
        return assignment_results, ()

    # Training and comparison run in this same process with no allocator
    # reset between them — a CUDA-heavy training sweep otherwise leaves the
    # caching allocator holding blocks that starve even the cheapest
    # comparison (e.g. the unpreconditioned baseline).
    release_device_memory()

    compared = run_loaded_comparison_batch(cfg, case_config_path, settings, timings=timings)
    return assignment_results, compared
