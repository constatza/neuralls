"""One assignment's dlkit training: its settings prepared, then its result finalized to files.

Finalization writes the two files a ``train-*`` stage outputs: the checkpoint the job left on
disk, copied to the assignment's ``model.ckpt``, and its fit record. MLflow sees only the job's
live logs, which dlkit writes to the session store patched into its settings.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dlkit.common.results import OptimizationResult
from dlkit.common.results import TrainingResult as DlkitTrainingResult
from dlkit.engine.workflows.multi_run import RunSpec
from dlkit.infrastructure.config.core.patching import patch_model

from neuralls.composition.assignments._dataset_assembly import (
    _extra_feature_names_from_settings,
    _load_and_prepare_data,
    resolve_dataset_format,
)
from neuralls.composition.assignments._job_types import DlkitJobConfig
from neuralls.composition.assignments._settings_pipeline import _configure_training_pipeline
from neuralls.composition.assignments._training_artifacts import (
    MissingCheckpointError,
    _build_training_run_config,
    _resolve_local_training_checkpoint,
    fit_tracking,
)
from neuralls.composition.assignments.assembler import AssignmentIdentity, load_assignment
from neuralls.composition.assignments.runtime_dataset_contract import (
    RuntimeDatasetContract,
    default_training_dataset_contract,
)
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.domain.solver.models.cost import FitFolds, FitRecord
from neuralls.platform.config.loaders import load_tracking_config
from neuralls.platform.config.models.dataset_source import DatasetSource
from neuralls.platform.config.models.workspace import AssignmentWorkspace, RunnableAssignment
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.storage.trained_model import (
    TrainedModelFiles,
    write_checkpoint,
    write_fit_record,
)
from neuralls.platform.tracking.mlflow import MlflowRunConfig
from neuralls.platform.tracking.run_names import render_training_subject, run_name_text
from neuralls.shared.digest import Digest
from neuralls.shared.types import DatasetId

_DEFAULT_TRACKING_BACKEND = "mlflow"
"""dlkit's tracking backend when the shared tracking config names none."""


def _unwrap_execution_result(
    result: DlkitTrainingResult | OptimizationResult,
) -> DlkitTrainingResult:
    """Normalize dlkit's execute() results to the underlying training result.

    A `train` job's `execute()` returns a `TrainingResult` directly; a
    `search` job's returns an `OptimizationResult` wrapping the best trial's
    `TrainingResult` in `.training_result` — delegated to
    `OptimizationResult.as_training_result()`, which raises `WorkflowError`
    if every trial failed or was pruned, rather than silently returning the
    wrong (wrapper) object.

    Args:
        result: Whatever dlkit's `execute()` (or a multirun child's dispatch)
            returned for this assignment.

    Returns:
        The underlying `TrainingResult`.
    """
    if isinstance(result, OptimizationResult):
        return result.as_training_result()
    return result


def _tracking_backend(tracking_config: Path) -> str:
    """The dlkit tracking backend (``"mlflow"`` or ``"none"``) the shared tracking config names."""
    shared_tracking = load_tracking_config(tracking_config)
    return shared_tracking.backend if shared_tracking else _DEFAULT_TRACKING_BACKEND


@dataclass(frozen=True, slots=True)
class PreparedTraining:
    """Fully-resolved training inputs, ready for a single ``execute()`` call.

    Owns a temporary workspace directory (``tmp_path``) that must outlive both
    the ``execute()`` call and the subsequent ``finalize_prepared_training()``
    call — release it with ``cleanup_prepared_training()`` once finalization
    has completed (success or failure).
    """

    workflow_settings: DlkitJobConfig
    run_config: MlflowRunConfig
    tracking_store: TrackingStore
    tmp_path: Path
    workspace: AssignmentWorkspace
    assignment: RunnableAssignment
    presentation: TrainingPresentation
    contract: RuntimeDatasetContract


def prepare_training_settings(
    *,
    config_path: Path,
    data_source: DatasetSource,
    settings: NeurallsSettings,
    identity: AssignmentIdentity,
    presentation: TrainingPresentation,
    experiment_name: str,
    tracking_store: TrackingStore,
    tracking_config: Path,
) -> PreparedTraining:
    """Resolve one assignment's dataset, config, and dlkit settings for training.

    The returned ``PreparedTraining.tmp_path`` is a real (not context-managed)
    temp directory — the caller must eventually call
    ``cleanup_prepared_training()`` on the result, after ``execute()`` and
    ``finalize_prepared_training()`` have both run.

    Args:
        config_path: Path to a job configuration TOML.
        data_source: Where the dataset configuration is read from.
        settings: The roots the assignment is loaded with.
        identity: Registry identity of the assignment being prepared, threaded
            straight through to `load_assignment`.
        presentation: What the run trains; its name and labels are rendered from it.
        experiment_name: The case config's MLflow experiment.
        tracking_store: The session's store, patched into the job's settings.
        tracking_config: The shared tracking config naming dlkit's tracking backend.

    Returns:
        PreparedTraining ready to pass to ``execute()`` and then
        ``finalize_prepared_training()``.
    """
    tmp_path = Path(tempfile.mkdtemp(prefix="neuralls_train_"))
    try:
        assignment = load_assignment(
            job_config_path=config_path,
            data_source=data_source,
            neuralls_settings=settings,
            output_root=tmp_path,
            identity=identity,
        )
        workspace = assignment.workspace
        contract = default_training_dataset_contract()
        arrays, features, targets = _load_and_prepare_data(assignment.settings, workspace, contract)
        run_config = _build_training_run_config(
            identity=AssignmentIdentity.from_spec(assignment.spec),
            presentation=presentation,
            experiment_name=experiment_name,
            workspace_root=workspace.root_dir,
        )
        workflow_settings, workspace = _configure_training_pipeline(
            assignment.settings,
            workspace,
            features,
            targets,
            contract,
            resolve_dataset_format(arrays),
        )
        workflow_settings = patch_model(
            workflow_settings,
            {
                "tracking": {
                    "backend": _tracking_backend(tracking_config),
                    "uri": tracking_store.uri,
                }
            },
        )
    except Exception:
        shutil.rmtree(tmp_path, ignore_errors=True)
        raise

    return PreparedTraining(
        workflow_settings=workflow_settings,
        run_config=run_config,
        tracking_store=tracking_store,
        tmp_path=tmp_path,
        workspace=workspace,
        assignment=assignment,
        presentation=presentation,
        contract=contract,
    )


def cleanup_prepared_training(prepared: PreparedTraining) -> None:
    """Remove a prepared training run's temporary workspace directory.

    Call once ``finalize_prepared_training()`` (or an earlier failure) has
    finished needing ``prepared.tmp_path`` on disk.
    """
    shutil.rmtree(prepared.tmp_path, ignore_errors=True)


def to_run_spec(prepared: PreparedTraining) -> RunSpec:
    """Build a dlkit multirun ``RunSpec`` for one already-prepared assignment.

    dlkit's ``MultiRunOrchestrator`` merges ``RunSpec.tags`` into the child's own
    ``experiment.tags`` and names the child's run ``run_name``.
    """
    return RunSpec(
        id=prepared.assignment.spec.assignment_id,
        label=render_training_subject(
            prepared.presentation.subject, prepared.presentation.notation
        ),
        settings=prepared.workflow_settings,
        run_name=run_name_text(prepared.run_config.name),
        tags=dict(prepared.run_config.tags),
    )


def finalize_prepared_training(
    prepared: PreparedTraining,
    execution_result: DlkitTrainingResult | OptimizationResult,
    *,
    wall_time_s: float,
    dataset: DatasetId,
    split_digest: Digest,
    files: TrainedModelFiles,
) -> FitRecord:
    """Write one finished job's checkpoint and fit record to ``files``.

    The checkpoint is the one the job left on disk (`_resolve_local_training_checkpoint`),
    copied over ``files.checkpoint`` in place; the fit record is written after it, so a
    record always names a complete checkpoint. Must be called while ``prepared.tmp_path``
    still exists on disk — call ``cleanup_prepared_training(prepared)`` afterward regardless
    of outcome.

    Args:
        prepared: The assignment's prepared training inputs.
        execution_result: What the job returned: a ``TrainingResult`` for a ``train`` job,
            an ``OptimizationResult`` for a ``search`` job.
        wall_time_s: The job's measured wall time.
        dataset: The dataset the job trained on: its directory's name, its config's id.
        split_digest: Content digest of the dataset's pinned split the job read.
        files: Where the assignment's checkpoint and fit record go.

    Returns:
        The written fit record.

    Raises:
        WorkflowError: A search job's every trial failed or was pruned.
        MissingCheckpointError: The job left no checkpoint on disk.
        TrackingStoreMismatchError: dlkit reports a run in a store other than the session's.
        OSError: A file could not be written.
    """
    training_result = _unwrap_execution_result(execution_result)
    checkpoint = _resolve_local_training_checkpoint(
        training_result=training_result, workspace=prepared.workspace
    )
    if checkpoint is None:
        raise MissingCheckpointError(prepared.workspace.checkpoint_dir)
    record = FitRecord(
        wall_time_s=wall_time_s,
        dataset=dataset,
        folds=FitFolds.TRAIN_AND_VALIDATION,
        split_digest=split_digest,
        extra_feature_names=tuple(
            _extra_feature_names_from_settings(prepared.workflow_settings, prepared.contract)
        ),
        tracking=fit_tracking(training_result, prepared.tracking_store),
    )
    write_checkpoint(checkpoint, files.checkpoint)
    write_fit_record(files.fit_record, record)
    return record
