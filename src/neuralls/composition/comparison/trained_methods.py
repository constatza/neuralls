"""Turn a method's data source into the origin and config compare runs and the report checks.

Compare and the report both pass every method through `resolve_method`, so the configuration a
result records and the one the report expects of it are built by one function. A method that
loads trained models reads each model's fit record (its ``train-*`` stage's out): the record
must be of the dataset the case trains the model on, and of that dataset's split as it is now,
else the model is stale and nothing runs. Its checkpoint ref then points at the model's
checkpoint, and a network that takes extra inputs gets the names its training recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    Checkpoints,
    InlineFit,
    MethodDataOrigin,
    MethodDataSource,
    NoFitData,
    RecordedModel,
    TrainedModel,
    dataset_id_of,
)
from neuralls.platform.config.models.checkpoint_refs import CheckpointRefBearing
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.storage.trained_model import read_fit_record
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import content_digest
from neuralls.shared.errors import ReasonedError
from neuralls.shared.types import AssignmentId

EXTRA_INPUT_NAMES_FIELD = "extra_input_names"
"""The field of a checkpoint ref that names the dataset arrays its network takes."""


class StaleFitReason(StrEnum):
    """Why a trained model's fit record does not fit its assignment as the case declares it."""

    OTHER_DATASET = "other_dataset"
    """The record names another dataset than the one the case trains the assignment on."""
    OTHER_SPLIT = "other_split"
    """The dataset's pinned split changed since the model was fit."""


class StaleFitRecordError(ReasonedError[StaleFitReason], ValueError):
    """A trained model whose fit record is not of its assignment's current dataset: retrain it.

    Attributes:
        assignment: The assignment.
    """

    def __init__(self, reason: StaleFitReason, assignment: AssignmentId) -> None:
        super().__init__(
            reason,
            f"The trained model of assignment '{assignment}' is stale ({reason.value}); "
            "rerun its train stage.",
        )
        self.assignment = assignment

    def _constructor_args(self) -> tuple[object, ...]:
        return (self.reason, self.assignment)


@dataclass(frozen=True, slots=True)
class RunnableMethod:
    """A method as it runs: its config with its trained models filled in, and its origin.

    Attributes:
        config: The configuration the method is built and recorded with.
        origin: What it is built from besides the comparison matrix.
    """

    config: PreconditionerConfig
    origin: MethodDataOrigin


def resolve_method(config: PreconditionerConfig, source: MethodDataSource) -> RunnableMethod:
    """``config`` and its origin as compare builds the method and the report checks its result.

    Raises:
        FileNotFoundError: A trained model's fit record or its dataset's split does not exist.
        InvalidFitRecordError: A fit record is malformed.
        StaleFitRecordError: A fit record is of another dataset or split.
    """
    match source:
        case NoFitData() | InlineFit():
            return RunnableMethod(config, source)
        case Checkpoints(models=models):
            origin = CheckpointBased(tuple(_recorded(model) for model in models))
            return RunnableMethod(_with_trained_models(config, origin), origin)
        case unreachable:
            assert_never(unreachable)


def _recorded(model: TrainedModel) -> RecordedModel:
    record = read_fit_record(model.files.fit_record)
    if record.dataset != dataset_id_of(model.dataset_dir):
        raise StaleFitRecordError(StaleFitReason.OTHER_DATASET, model.assignment)
    if record.split_digest != content_digest(model.dataset_dir / SPLIT_FILENAME):
        raise StaleFitRecordError(StaleFitReason.OTHER_SPLIT, model.assignment)
    return RecordedModel(model, record)


def _with_trained_models(
    config: PreconditionerConfig, origin: CheckpointBased
) -> PreconditionerConfig:
    """``config`` with each checkpoint ref pointed at its assignment's trained model.

    A ref that takes extra inputs takes the ones its model's training recorded.
    """
    if not isinstance(config, CheckpointRefBearing):
        return config
    by_assignment = {recorded.model.assignment: recorded for recorded in origin.models}
    resolved = []
    for label, ref in config.checkpoint_refs():
        recorded = by_assignment[AssignmentId(str(ref.assignment))]
        update: dict[str, object] = {"resolved_checkpoint_path": recorded.model.files.checkpoint}
        if EXTRA_INPUT_NAMES_FIELD in type(ref).model_fields:
            update[EXTRA_INPUT_NAMES_FIELD] = recorded.record.extra_feature_names
        resolved.append((label, ref.model_copy(update=update)))
    return config.with_resolved_refs(tuple(resolved))
