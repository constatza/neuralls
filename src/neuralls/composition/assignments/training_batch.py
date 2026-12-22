"""Batch training workflow: prepare/reuse-check every assignment, then train them as one dlkit multirun sweep.

This module provides the main orchestration functions for running assignments
(one job run on one dataset):
- `run_assignment()`: Reuse-check one assignment's already-generated dataset
  and either report a cache-hit success or prepare it for the sweep.
- `run_assignment_sweep()`: Run every assignment from one case config as a
  single dlkit multirun sweep — the one training-stage implementation shared
  by both the `neuralls train` and `neuralls run` CLI commands.

Architecture:
    1. Data generation is a separate, earlier stage (`generation.multi_generation
       .generate_batch`) — this module assumes it already ran and only reads
       what's on disk. It never generates a dataset itself.
    2. Model training (with checkpoint detection) - dlkit's run_multirun_spec()
    3. Solver comparison (separate) - run_comparison_batch()

Note:
    This orchestrator does NOT handle dataset generation or solver comparisons.
    Use `composition.assignments.case_pipeline.run_case_pipeline()`, which
    composes `generate_batch()`, this sweep, and `run_comparison_batch()` as
    three independent stages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from dlkit.common import ChildFailure, ChildOutcome, ChildPlannedEvent, ChildSuccess, LifecycleHooks
from dlkit.common.results import MultiRunResult, OptimizationResult, WorkflowResult
from dlkit.common.results import TrainingResult as DlkitTrainingResult
from dlkit.engine.workflows.multi_run import MultiRunSpec
from dlkit.interfaces.api import run_multirun_spec
from loguru import logger

from neuralls.application.models import (
    AssignmentFailed,
    AssignmentResult,
    AssignmentSucceeded,
)
from neuralls.composition.assignments.assembler import (
    AssignmentIdentity,
    load_assignment_batch,
    load_validated_case_config,
)
from neuralls.composition.assignments.assignment_subjects import (
    case_notation,
    training_presentations,
)
from neuralls.composition.assignments.training import (
    PreparedTraining,
    cleanup_prepared_training,
    finalize_prepared_training,
    prepare_training_settings,
    to_run_spec,
)
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.identity.gate import reuse_lookup
from neuralls.composition.identity.training import dataset_unchanged_since, training_identity
from neuralls.composition.tracking.run_specs import build_session_run_spec
from neuralls.composition.tracking.services import MLFLOW_TRACKING, TrackingServices
from neuralls.domain.identity import Reused
from neuralls.domain.presentation.run_names import TrainingPresentation, training_dataset
from neuralls.domain.presentation.titles import ComparisonScopePresentation, session_title
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.loaders import load_data_config
from neuralls.platform.config.models.dataset_identity import resolve_dataset_identity
from neuralls.platform.config.models.workspace import AssignmentSpec, RunnableAssignment
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.storage.dataset_readers import resolve_dataset_artifacts
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.tracking.environment import scoped_mlflow_environment
from neuralls.platform.tracking.mlflow import (
    finalize_session_parent_run,
    mlflow_environment,
    resolve_session_tracking,
)
from neuralls.platform.tracking.mlflow_client import (
    log_metric_to_run,
    mark_run_failed,
)
from neuralls.platform.tracking.run_names import render_training_label, run_name_text
from neuralls.platform.tracking.runtime_environment import neuralls_revision
from neuralls.shared.constants import (
    TRAINING_CHILD_DURATION_METRIC_KEY,
    TRAINING_CHILD_PEAK_MEMORY_METRIC_KEY,
)
from neuralls.shared.device import (
    ResourceUsageToken,
    begin_resource_usage,
    end_resource_usage,
    release_device_memory,
    resolve_device,
)


@dataclass(frozen=True, slots=True)
class TrackedSession:
    """The MLflow session parent run a sweep trained under, and the store holding it.

    Attributes:
        store: Tracking store that holds the run.
        parent_run_id: The session parent run's id.
    """

    store: TrackingStore
    parent_run_id: str


@dataclass(frozen=True, slots=True)
class AssignmentSweepResult:
    """Outcome of running every assignment in one case config as a sweep.

    Args:
        results: Per-assignment outcomes, in case-config declaration order.
        session: The session parent run the sweep trained under, or None when
            nothing needed training, so no session run was opened.
    """

    results: list[AssignmentResult]
    session: TrackedSession | None


def run_assignment(
    *,
    settings: NeurallsSettings,
    spec: AssignmentSpec,
    force: bool,
    presentation: TrainingPresentation,
    experiment_name: str,
    tracking_store: TrackingStore,
    tracking: TrackingServices = MLFLOW_TRACKING,
) -> AssignmentResult | PreparedTraining:
    """Reuse-check one assignment's already-generated dataset and prepare it for the sweep.

    Assumes dataset generation is a separate, earlier stage
    (`generation.multi_generation.generate_batch`) that already ran — this
    function only reads what's on disk; it never generates anything. If the
    dataset genuinely doesn't exist, resolving its artifacts below fails with
    a clear "re-run the generation pipeline" error.

    This function performs everything a dlkit multirun sweep child can't do for
    itself, ahead of `run_assignment_sweep()` building that sweep:
    1. Load data configuration from TOML file
    2. Resolve the already-generated dataset's artifacts (manifest + .npy + CSR zarr group)
    3. Check MLflow for an already-completed run of this assignment, keyed on both
       assignment_id and a fingerprint of the dataset's files — a dataset
       regenerated since that run no longer matches, so training reruns automatically
       (skip if a match is found and force=False)
    4. If training is needed, resolve dlkit settings via `prepare_training_settings()`

    Args:
        spec: The assignment to run — its config paths and its registry identity.
        force: If True, retrain even if a completed run already exists. If False, reuse it.
        presentation: What the assignment trains; its run name and labels are rendered from it.
        tracking_store: Store checked for a prior completed run, and trained into.
        tracking: Source of the reuse lookup.

    Returns:
        An `AssignmentSucceeded` (a completed MLflow run already
        exists and `force=False`) or an `AssignmentFailed` (the dataset was never
        generated, the reuse check, or dlkit settings preparation raised).
        Otherwise a `PreparedTraining` ready to become one child of the
        training sweep in `run_assignment_sweep()`.

    Note:
        For solver comparison, use run_comparison_batch() after training completes.
        This function only reuse-checks and prepares models for training.

    Example:
        >>> outcome = run_assignment(
        ...     settings=settings,
        ...     spec=assignment.spec,
        ...     force=False,
        ...     presentation=presentation,
        ...     experiment_name="case/config",
        ...     tracking_store=ServerStore(url="http://localhost:5000"),
        ... )
        >>> isinstance(outcome, AssignmentSucceeded) and outcome.status
        'Success'
    """
    assignment_id = spec.assignment_id
    try:
        # Step 1: Load data configuration and resolve the already-generated
        # dataset's directory. Fails fast if the dataset config has no
        # resolvable identity — the resolved name itself isn't needed here
        # now that the checkpoint-dir computation that used it has moved to
        # MLflow (Step 2 below).
        data_cfg = load_data_config(spec.data_source, settings)
        resolve_dataset_identity(data_cfg=data_cfg)
        if data_cfg.output.data_dir is None:
            data_cfg = data_cfg.model_copy(
                update={"output": data_cfg.output.with_data_dir(settings.processed_dir)}
            )
        if data_cfg.output.data_dir is None:
            raise ValueError("output.data_dir could not be resolved")
        data_dir = data_cfg.output.data_dir / data_cfg.id
        artifacts = resolve_dataset_artifacts(data_dir)
        missing = [
            str(p)
            for p in (artifacts.rhs.path, artifacts.solutions.path, artifacts.matrix.path)
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Required data files not found in {data_dir}:\n  - " + "\n  - ".join(missing)
            )
        identity = training_identity(
            job_config_path=spec.job_config_path,
            data_source=spec.data_source,
            settings=settings,
        )

        # Step 2: Check MLflow for a completed run with this exact identity — the
        # same dataset content and effective job settings. Nothing is reused
        # locally; whatever needs the checkpoint later (comparison, inference)
        # resolves it independently through the same identity. Any change to
        # those inputs changes the key, so training reruns automatically.
        existing = reuse_lookup(
            tracking,
            tracking_store=tracking_store,
            experiment=experiment_name,
            identity=identity,
            force=force,
            label=assignment_id,
            require_checkpoint=True,
        )

        # Step 3: Skip training if a completed run already exists; otherwise resolve
        # this assignment's dlkit settings so the caller can add it to the sweep.
        match existing:
            case Reused(run_id=str() as reused_run_id):
                return AssignmentSucceeded(
                    assignment_id=assignment_id,
                    presentation=presentation,
                    mlflow_run_id=reused_run_id,
                )
            case Reused(run_id=None):
                raise RuntimeError("The reusable training run carries no MLflow run id.")
            case None:
                pass

        return prepare_training_settings(
            config_path=spec.job_config_path,
            data_source=spec.data_source,
            settings=settings,
            identity=AssignmentIdentity.from_spec(spec),
            presentation=presentation,
            experiment_name=experiment_name,
            tracking_store=tracking_store,
            batched=True,
            extra_tags=identity.tags(),
        )
    except Exception as exc:  # noqa: BLE001
        # Broad by design: one assignment's failure (including dlkit-internal
        # errors, e.g. a leaked MLflow run from a prior search job) must never
        # abort the rest of the batch.
        logger.error("{} failed: {}", render_training_label(presentation), exc)
        return AssignmentFailed(
            assignment_id=assignment_id,
            presentation=presentation,
            error=str(exc),
        )


def _finalize_assignment_child(
    *,
    prepared: PreparedTraining,
    execution_result: DlkitTrainingResult | OptimizationResult,
    settings: NeurallsSettings,
    tracking: TrackingServices,
) -> AssignmentResult:
    """Finalize one successful multirun child: make its checkpoint durable in MLflow.

    Converts a durability failure into a `AssignmentFailed` rather than
    raising — mirrors `run_assignment()`'s original per-assignment failure
    isolation, which used to cover the full train+finalize path via `train_model()`.
    This also catches `finalize_prepared_training`'s `WorkflowError` when a
    `search` job's every trial failed or was pruned (no training result to
    retrain) — surfaced as a clear `Failed` status, not a downstream crash.

    Args:
        prepared: This assignment's prepared training inputs.
        execution_result: The multirun child's dispatch result — a
            `TrainingResult` directly for a `train` job, or an
            `OptimizationResult` for a `search` job.
        settings: Runtime settings, used to re-verify the dataset is unchanged.

    Returns:
        `AssignmentSucceeded` or `AssignmentFailed`.
    """
    spec = prepared.assignment.spec
    try:
        coords = finalize_prepared_training(prepared, execution_result, tracking)
        if not dataset_unchanged_since(prepared.run_config.tags, spec.data_source, settings):
            mark_run_failed(run_id=coords.run_id, tracking_uri=coords.tracking_store.uri)
            raise RuntimeError(
                f"Dataset for assignment '{spec.assignment_id}' changed while it was training; "
                "the run was marked FAILED. Re-run training."
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("{} failed: {}", render_training_label(prepared.presentation), exc)
        return AssignmentFailed(
            assignment_id=spec.assignment_id,
            presentation=prepared.presentation,
            error=str(exc),
        )
    logger.info(f"Training complete: run {coords.run_id}")
    return AssignmentSucceeded(
        assignment_id=spec.assignment_id,
        presentation=prepared.presentation,
        mlflow_run_id=coords.run_id,
    )


class _ChildTimingTracker:
    """Times each multirun sweep child from dispatch to completion/failure.

    dlkit hardcodes ``duration_seconds=0.0`` for every training executor
    (one-shot ``Fittable.fit()`` and ordinary Lightning-``Trainer`` training
    alike — confirmed by reading both `OneShotFitExecutor` and
    `VanillaExecutor`), so no job kind's real duration ever reaches MLflow on
    its own. This measures it from the outside instead, bridging
    `LifecycleHooks`' two separate callback invocations
    (`on_child_planned` at dispatch, `on_child_completed`/`on_child_failed`
    at the end) via `shared.device.begin_resource_usage`/`end_resource_usage`,
    then logs the result onto the child's own MLflow run — see
    `shared.constants.TRAINING_CHILD_DURATION_METRIC_KEY`. Only ever sees
    `child_id`/`run_id`, generic over `train`/`search` alike; a future
    job kind is covered automatically.

    Also takes over `_release_device_memory_on_child_outcome`'s old job:
    dlkit's `MultiRunOrchestrator` runs every sweep child sequentially in one
    process, with no allocator reset between them — a CUDA-heavy child that
    OOMs (or merely peaks high) otherwise leaves the caching allocator
    holding those blocks for every child that follows, turning one real
    failure into a cascade of identical-looking ones.
    """

    def __init__(self, tracking_store: TrackingStore) -> None:
        self._tracking_store = tracking_store
        self._tokens: dict[str, ResourceUsageToken] = {}

    def on_planned(self, event: ChildPlannedEvent) -> None:
        """`LifecycleHooks.on_child_planned`: start timing this child."""
        self._tokens[event.child_id] = begin_resource_usage(resolve_device())

    def on_finished(self, outcome: ChildSuccess | ChildFailure) -> None:
        """`LifecycleHooks.on_child_completed`/`on_child_failed`: log duration, release memory."""
        self._log_duration_if_available(outcome)
        release_device_memory()

    def _log_duration_if_available(self, outcome: ChildSuccess | ChildFailure) -> None:
        """Log this child's measured duration/memory, if it was timed and has a run."""
        token = self._tokens.pop(outcome.child_id, None)
        if token is None or outcome.run_id is None:
            return
        usage = end_resource_usage(token)
        try:
            log_metric_to_run(
                outcome.run_id,
                TRAINING_CHILD_DURATION_METRIC_KEY,
                usage.wall_time_seconds,
                self._tracking_store.uri,
            )
            log_metric_to_run(
                outcome.run_id,
                TRAINING_CHILD_PEAK_MEMORY_METRIC_KEY,
                usage.peak_memory_bytes,
                self._tracking_store.uri,
            )
        except Exception as exc:  # noqa: BLE001
            # A metrics failure must never turn a real training success/failure
            # into something worse — warn and move on.
            logger.warning(
                "Failed to log child duration/memory for run {}: {}", outcome.run_id, exc
            )


def run_assignment_sweep(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    *,
    force: bool = False,
    tracking: TrackingServices = MLFLOW_TRACKING,
) -> AssignmentSweepResult:
    """Run training for every assignment defined in one case config.

    Assumes dataset generation is a separate, earlier stage — see the module
    docstring. This is the main orchestrator for running multiple assignments:
    model training (with MLflow-backed reuse unless force=True), dispatched
    as one dlkit multirun sweep across every assignment that needs it.

    POD recipe assignments are left out (the comparison fits them), so a case of
    POD assignments only trains nothing and opens no MLflow session.
    Assignments whose MLflow reuse check finds a completed run are resolved
    immediately without joining the sweep. Failed assignments — whether the
    failure happened during dataset resolution/preparation or during the
    sweep itself — don't stop the batch; each returns a result with status.

    Args:
        case_config_path: Path to a case config defining all assignments
        settings: Runtime settings resolved by the caller.
        force: If True, retrain all models even if a completed run already exists
        tracking: Source of the reuse lookups, clients and lease managers.

    Returns:
        `AssignmentSweepResult` with one `AssignmentResult` per trained assignment
        (success or failure, in the same order as the case config's
        `[[assignments]]`), plus the sweep's MLflow session parent run
        identity for aggregate reporting (`training_metric_report.write_metric_report`).

    Note:
        For dataset generation and solver comparison, use
        `composition.assignments.case_pipeline.run_case_pipeline()`, which
        composes `generate_batch()`, this sweep, and `run_comparison_batch()`:
        >>> from neuralls.composition.assignments.case_pipeline import run_case_pipeline
        >>> from neuralls.composition.generation.default_services import generation_timings_for
        >>> run_case_pipeline(
        ...     case_config_path, settings, timings=generation_timings_for(case_config_path.path)
        ... )

    Example:
        >>> sweep = run_assignment_sweep(
        ...     CaseConfigPath.resolve(Path("case.toml")),
        ...     settings,
        ...     force=False,
        ... )
        >>> success_count = sum(1 for r in sweep.results if r.status == "Success")
        >>> print(f"{success_count}/{len(sweep.results)} assignments succeeded")
    """
    case_path = case_config_path.path

    # Load every assignment dlkit trains; POD recipes are fitted inside the comparison.
    batch = load_assignment_batch(case_path, settings)
    assignments = batch.assignments
    if not assignments:
        return AssignmentSweepResult(results=[], session=None)

    logger.info(f"Training {len(assignments)} assignments from {case_path}")

    # Resolve the case-level MLflow topology once. Every assignment needing
    # training joins one dlkit multirun sweep below — dlkit owns that sweep's
    # parent run's lifecycle and per-child failure isolation natively.
    cfg, config_dir = load_validated_case_config(case_path, settings)
    presentations = training_presentations(
        cfg,
        config_dir=config_dir,
        settings=settings,
        assignment_ids=[assignment.spec.assignment_id for assignment in assignments],
        load_dataset=load_dataset_presentation,
        splits=FS_SPLIT_STORE,
    )
    store = resolve_session_tracking(settings).store
    experiment_name = case_config_path.experiment_name

    with scoped_mlflow_environment(mlflow_environment(store)):
        session_run, session_tags = build_session_run_spec(
            title=session_title(
                [
                    ComparisonScopePresentation(training_dataset(p.subject))
                    for p in presentations.values()
                ]
            ),
            notation=case_notation(cfg),
            case_config_path=case_path,
            experiment_name=experiment_name,
            phase="session_training",
            revision=neuralls_revision(),
        )

        resolved, pending = _prepare_assignments(
            assignments,
            presentations=presentations,
            settings=settings,
            force=force,
            experiment_name=experiment_name,
            tracking_store=store,
            tracking=tracking,
        )
        if not pending:
            return AssignmentSweepResult(
                results=[resolved[a.spec.assignment_id] for a in assignments],
                session=None,
            )
        sweep_result = _run_training_sweep(
            pending,
            experiment_name=experiment_name,
            parent_run_name=run_name_text(session_run),
            parent_tags=dict(session_tags.as_mlflow_tags()),
            tracking_store=store,
        )
        results_by_id = resolved | {
            child.child_id: _child_result(
                child, pending[child.child_id], settings=settings, tracking=tracking
            )
            for child in sweep_result.children
        }
        finalize_session_parent_run(
            store=store,
            run_id=sweep_result.parent_run_id,
            status="FINISHED" if all(r.is_success for r in results_by_id.values()) else "FAILED",
        )

    return AssignmentSweepResult(
        results=[results_by_id[assignment.spec.assignment_id] for assignment in assignments],
        session=TrackedSession(store=store, parent_run_id=sweep_result.parent_run_id),
    )


def _prepare_assignments(
    assignments: Sequence[RunnableAssignment],
    *,
    presentations: Mapping[str, TrainingPresentation],
    settings: NeurallsSettings,
    force: bool,
    experiment_name: str,
    tracking_store: TrackingStore,
    tracking: TrackingServices,
) -> tuple[dict[str, AssignmentResult], dict[str, PreparedTraining]]:
    """Resolve reused or failed assignments at once; prepare the rest as sweep children.

    Returns the resolved results and the prepared children, both keyed by assignment id.
    """
    resolved: dict[str, AssignmentResult] = {}
    pending: dict[str, PreparedTraining] = {}
    for assignment in assignments:
        spec = assignment.spec
        presentation = presentations[spec.assignment_id]
        logger.info(f"\n{'=' * 60}")
        logger.info("Training: {}", render_training_label(presentation))
        logger.info(f"{'=' * 60}")
        outcome = run_assignment(
            settings=settings,
            spec=spec,
            force=force,
            presentation=presentation,
            experiment_name=experiment_name,
            tracking_store=tracking_store,
            tracking=tracking,
        )
        match outcome:
            case PreparedTraining():
                pending[spec.assignment_id] = outcome
            case AssignmentSucceeded() | AssignmentFailed():
                resolved[spec.assignment_id] = outcome
            case _ as unreachable:
                assert_never(unreachable)
    return resolved, pending


def _run_training_sweep(
    pending: Mapping[str, PreparedTraining],
    *,
    experiment_name: str,
    parent_run_name: str,
    parent_tags: dict[str, str],
    tracking_store: TrackingStore,
) -> MultiRunResult[ChildOutcome[WorkflowResult]]:
    """Dispatch every prepared assignment as one dlkit multirun sweep."""
    child_timing = _ChildTimingTracker(tracking_store)
    return run_multirun_spec(
        MultiRunSpec(
            experiment_name=experiment_name,
            parent_run_name=parent_run_name,
            parent_tags=parent_tags,
            failure_policy="continue",
            children=tuple(to_run_spec(prepared) for prepared in pending.values()),
        ),
        hooks=LifecycleHooks(
            on_child_planned=child_timing.on_planned,
            on_child_completed=child_timing.on_finished,
            on_child_failed=child_timing.on_finished,
        ),
    )


def _child_result(
    child: ChildOutcome[WorkflowResult],
    prepared: PreparedTraining,
    *,
    settings: NeurallsSettings,
    tracking: TrackingServices,
) -> AssignmentResult:
    """Finalize one sweep child into its assignment result, then release its temp files."""
    try:
        match child:
            case ChildSuccess(result=DlkitTrainingResult() | OptimizationResult() as result):
                return _finalize_assignment_child(
                    prepared=prepared,
                    execution_result=result,
                    settings=settings,
                    tracking=tracking,
                )
            case ChildSuccess(result=other):
                return AssignmentFailed(
                    assignment_id=child.child_id,
                    presentation=prepared.presentation,
                    error=f"training sweep child returned a {type(other).__name__}",
                )
            case ChildFailure():
                logger.error(
                    "{} failed: {}", render_training_label(prepared.presentation), child.message
                )
                return AssignmentFailed(
                    assignment_id=child.child_id,
                    presentation=prepared.presentation,
                    error=child.message,
                )
            case _ as unreachable:
                assert_never(unreachable)
    finally:
        cleanup_prepared_training(prepared)
