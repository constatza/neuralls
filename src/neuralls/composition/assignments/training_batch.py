"""Train one train unit: its assignment as a dlkit multirun sweep of one child, finalized to files.

The ``train-*`` stage and ``neuralls train`` run the same `train_unit`: the stage on the unit
file it is given, the command on each train unit of a case rendered in memory (`train_case`).
The sweep keeps a session parent run in the tracking store for viewing; the outputs are the
checkpoint and the fit record (`platform/storage/trained_model.py`). Dataset generation is a
separate, earlier stage: training only reads what is on disk.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from dlkit.common import ChildFailure, ChildOutcome, ChildPlannedEvent, ChildSuccess, LifecycleHooks
from dlkit.common.errors import WorkflowError
from dlkit.common.results import MultiRunResult, OptimizationResult, WorkflowResult
from dlkit.common.results import TrainingResult as DlkitTrainingResult
from dlkit.engine.workflows.multi_run import MultiRunSpec
from dlkit.interfaces.api import run_multirun_spec
from loguru import logger

from neuralls.composition.assignments._training_artifacts import (
    MissingCheckpointError,
    TrackingStoreMismatchError,
)
from neuralls.composition.assignments.assembler import (
    AssignmentIdentity,
    load_validated_case_config,
)
from neuralls.composition.assignments.assignment_subjects import (
    case_notation,
    training_presentations,
)
from neuralls.composition.assignments.train_inputs import (
    TrainInputs,
    require_train_inputs,
    train_inputs,
)
from neuralls.composition.assignments.train_units import TrainUnit, train_units
from neuralls.composition.assignments.training import (
    PreparedTraining,
    cleanup_prepared_training,
    finalize_prepared_training,
    prepare_training_settings,
    to_run_spec,
)
from neuralls.composition.comparison.method_data_origin import dataset_id_of
from neuralls.composition.tracking.run_specs import build_session_run_spec
from neuralls.domain.presentation.run_names import TrainingPresentation, training_dataset
from neuralls.domain.presentation.titles import ComparisonScopePresentation, session_title
from neuralls.domain.solver.models.cost import FitRecord
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.dlkit_bridge import require_no_dlkit_overrides
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.storage.split_store import FsSplitStore
from neuralls.platform.storage.trained_model import TrainedModelFiles, TrainedModels
from neuralls.platform.tracking.environment import scoped_mlflow_environment
from neuralls.platform.tracking.mlflow import (
    finalize_session_parent_run,
    mlflow_environment,
    resolve_session_tracking,
)
from neuralls.platform.tracking.run_names import render_training_label, run_name_text
from neuralls.platform.tracking.runtime_environment import neuralls_revision
from neuralls.shared.device import (
    ResourceUsage,
    ResourceUsageToken,
    begin_resource_usage,
    end_resource_usage,
    release_device_memory,
    resolve_device,
)
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.types import AssignmentId, DatasetId

_FINALIZATION_ERRORS = (WorkflowError, MissingCheckpointError, TrackingStoreMismatchError, OSError)
"""What fails one finished job's finalization: no trial to keep, no checkpoint, a run in
another store, or a file that could not be written."""


@dataclass(frozen=True, slots=True)
class Trained:
    """An assignment trained: its checkpoint and fit record are written.

    Attributes:
        assignment: The assignment.
        files: Where its checkpoint and fit record were written.
        record: The fit record.
    """

    assignment: AssignmentId
    files: TrainedModelFiles
    record: FitRecord


@dataclass(frozen=True, slots=True)
class TrainingFailed:
    """An assignment whose training or finalization failed; nothing usable was written.

    Attributes:
        assignment: The assignment.
        error: Why it failed.
    """

    assignment: AssignmentId
    error: str


type TrainingOutcome = Trained | TrainingFailed


class TrainingFailedError(RuntimeError):
    """A ``train-*`` stage whose assignment failed to train.

    Attributes:
        assignment: The assignment.
        error: Why it failed.
    """

    def __init__(self, assignment: AssignmentId, error: str) -> None:
        super().__init__(f"Training assignment {assignment!r} failed: {error}")
        self.assignment = assignment
        self.error = error


class UnmeasuredChildError(RuntimeError):
    """A sweep child that finished without having been dispatched through the hooks.

    Attributes:
        child_id: The child.
    """

    def __init__(self, child_id: str) -> None:
        super().__init__(f"The training sweep's child {child_id!r} finished unmeasured.")
        self.child_id = child_id


class _ChildUsage:
    """Measures each sweep child from dispatch to its end, and frees device memory after it.

    dlkit reports ``duration_seconds=0.0`` for every training executor, so the fit's wall time
    is measured here, bridging ``on_child_planned`` (dispatch) and ``on_child_completed`` /
    ``on_child_failed`` (end). dlkit runs children in-process with no allocator reset, so a
    CUDA-heavy child would otherwise leave its cached blocks to the next unit's training.
    """

    def __init__(self) -> None:
        self._tokens: dict[str, ResourceUsageToken] = {}
        self._usages: dict[str, ResourceUsage] = {}

    def on_planned(self, event: ChildPlannedEvent) -> None:
        """`LifecycleHooks.on_child_planned`: start measuring this child."""
        self._tokens[event.child_id] = begin_resource_usage(resolve_device())

    def on_finished(self, outcome: ChildSuccess | ChildFailure) -> None:
        """`LifecycleHooks.on_child_completed`/`on_child_failed`: stop, release memory."""
        token = self._tokens.pop(outcome.child_id, None)
        if token is not None:
            self._usages[outcome.child_id] = end_resource_usage(token)
        release_device_memory()

    def of(self, child_id: str) -> ResourceUsage:
        """The measured usage of ``child_id``.

        Raises:
            UnmeasuredChildError: The child was never dispatched through `on_planned`.
        """
        match self._usages.get(child_id):
            case ResourceUsage() as usage:
                return usage
            case None:
                raise UnmeasuredChildError(child_id)

    def hooks(self) -> LifecycleHooks:
        """The lifecycle hooks the sweep reports its children to."""
        return LifecycleHooks(
            on_child_planned=self.on_planned,
            on_child_completed=self.on_finished,
            on_child_failed=self.on_finished,
        )


def train_case(
    case_path: CaseConfigPath, settings: NeurallsSettings
) -> tuple[TrainingOutcome, ...]:
    """Train each train unit of the case at ``case_path``, rendered in memory, in case order.

    The units are what the ``train-*`` stages run (`train_units`); a case of POD recipes only
    trains nothing.

    Raises:
        CheckoutNotFoundError: The case config is in no git checkout, which holds fit records.
        Every error of `train_unit`.
    """
    case, config_dir = load_validated_case_config(case_path.path, settings)
    models = TrainedModels(
        case_path.key, settings.output_dir, find_checkout_root(case_path.path).path
    )
    return tuple(
        train_unit(unit, case_path.path, settings, models)
        for unit in train_units(case, config_dir, settings)
    )


def train_unit(
    unit: TrainUnit, config_path: Path, settings: NeurallsSettings, models: TrainedModels
) -> TrainingOutcome:
    """Train the assignment of ``unit`` and write its checkpoint and fit record.

    Args:
        unit: The train unit.
        config_path: The file ``unit`` was read from: a unit file, or a case config whose
            units are rendered in memory. Its directory anchors the unit's registry paths.
        settings: The machine's roots.
        models: Where the case's trained models go.

    Returns:
        `Trained`, or `TrainingFailed` when dlkit's job or its finalization failed.

    Raises:
        DlkitOverridesError: A dlkit job patch variable (``DLKIT_<SECTION>__<key>``) is set.
        MissingTrainInputsError: An input the unit reads does not exist.
        Every error of `prepare_training_settings`.
    """
    require_no_dlkit_overrides(os.environ)
    config_dir = config_path.resolve().parent
    inputs = train_inputs(unit, config_dir, settings, models.checkout)
    require_train_inputs(inputs)
    split_digest = content_digest(inputs.split)
    presentation = training_presentations(
        unit.case,
        config_dir=config_dir,
        settings=settings,
        assignment_ids=[unit.assignment],
        load_dataset=load_dataset_presentation,
        splits=FsSplitStore(),
    )[unit.assignment]
    logger.info("Training: {}", render_training_label(presentation))
    store = resolve_session_tracking(settings).store
    experiment_name = models.key.experiment_name
    with scoped_mlflow_environment(mlflow_environment(store)):
        session_run, session_tags = build_session_run_spec(
            title=session_title(
                [ComparisonScopePresentation(training_dataset(presentation.subject))]
            ),
            notation=case_notation(unit.case),
            case_config_path=config_path,
            config=models.key,
            phase="session_training",
            revision=neuralls_revision(),
        )
        prepared = _prepare(unit, inputs, settings, presentation, experiment_name, store)
        usage = _ChildUsage()
        try:
            sweep = run_multirun_spec(
                MultiRunSpec(
                    experiment_name=experiment_name,
                    parent_run_name=run_name_text(session_run),
                    parent_tags=dict(session_tags.as_mlflow_tags()),
                    failure_policy="continue",
                    children=(to_run_spec(prepared),),
                ),
                hooks=usage.hooks(),
            )
            outcome = _sweep_outcome(
                sweep,
                prepared,
                usage,
                _FitData(dataset_id_of(inputs.dataset_dir), split_digest),
                models.files(unit.assignment),
            )
        finally:
            cleanup_prepared_training(prepared)
        finalize_session_parent_run(
            store=store,
            run_id=sweep.parent_run_id,
            status="FINISHED" if isinstance(outcome, Trained) else "FAILED",
        )
    return outcome


def _prepare(
    unit: TrainUnit,
    inputs: TrainInputs,
    settings: NeurallsSettings,
    presentation: TrainingPresentation,
    experiment_name: str,
    store: TrackingStore,
) -> PreparedTraining:
    """The dlkit settings of the unit's assignment, tracking to the session's ``store``."""
    binding = inputs.binding
    return prepare_training_settings(
        config_path=binding.job_config_path,
        data_source=binding.data_source,
        settings=settings,
        identity=AssignmentIdentity(
            assignment_id=unit.assignment,
            dataset_registry_id=binding.dataset_id,
            job_registry_id=binding.job_id,
        ),
        presentation=presentation,
        experiment_name=experiment_name,
        tracking_store=store,
        tracking_config=inputs.tracking_config,
    )


@dataclass(frozen=True, slots=True)
class _FitData:
    """The dataset a unit trains on and the digest of the split it read."""

    dataset: DatasetId
    split_digest: Digest


def _sweep_outcome(
    sweep: MultiRunResult[ChildOutcome[WorkflowResult]],
    prepared: PreparedTraining,
    usage: _ChildUsage,
    data: _FitData,
    files: TrainedModelFiles,
) -> TrainingOutcome:
    """The outcome of the sweep's one child, its checkpoint and fit record written on success."""
    assignment = AssignmentId(prepared.assignment.spec.assignment_id)
    match sweep.children:
        case (child,):
            pass
        case children:
            return TrainingFailed(
                assignment, f"the training sweep returned {len(children)} children, not one"
            )
    match child:
        case ChildSuccess(result=DlkitTrainingResult() | OptimizationResult() as result):
            try:
                record = finalize_prepared_training(
                    prepared,
                    result,
                    wall_time_s=usage.of(child.child_id).wall_time_seconds,
                    dataset=data.dataset,
                    split_digest=data.split_digest,
                    files=files,
                )
            except (*_FINALIZATION_ERRORS, UnmeasuredChildError) as error:
                logger.error("{} failed: {}", render_training_label(prepared.presentation), error)
                return TrainingFailed(assignment, str(error))
            logger.info(
                "Trained {}: {}", render_training_label(prepared.presentation), files.checkpoint
            )
            return Trained(assignment, files, record)
        case ChildSuccess(result=other):
            return TrainingFailed(
                assignment, f"the training sweep's child returned a {type(other).__name__}"
            )
        case ChildFailure(message=message):
            logger.error("{} failed: {}", render_training_label(prepared.presentation), message)
            return TrainingFailed(assignment, message)
        case unreachable:
            assert_never(unreachable)
