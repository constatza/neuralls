"""Turn a method's data source into the origin and config compare runs and the report checks.

Compare and the report both pass every method through `resolve_method`, so the configuration a
result records and the one the report expects of it are built by one function. A method that
loads trained models reads each model's fit record (its ``train-*`` stage's out): the record
must be of the dataset the case trains the model on, and of that dataset's split as it is now,
else the model is stale and nothing runs. A network that takes extra inputs gets the names its
training recorded, and the md5 of each model's checkpoint is part of the method's identity
(`RunnableMethod.identity`), so a retrained model makes the results of the old one stale.

Compare and eval also read the checkpoint itself, so before they run they check its md5
against its record (`require_current_model`); the report reads only the records. Compare then
loads the archived copy the record names (`RunnableMethod.trained_checkpoints`), not
``model.ckpt``: every checkout of the machine shares that file, so another one's training may
replace it after the check, while the archived copy of an md5 never changes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, assert_never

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
from neuralls.composition.comparison.models import canonical_method_config
from neuralls.composition.preconditioners.trained_checkpoints import (
    NO_TRAINED_CHECKPOINTS,
    TrainedCheckpoints,
)
from neuralls.platform.config.models.checkpoint_refs import CheckpointRefBearing
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.benchmark_events import TRAINED_MODELS_KEY
from neuralls.platform.storage.trained_model import (
    checkpoint_archive,
    checkpoint_md5,
    read_fit_record,
)
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import Json, content_digest
from neuralls.shared.errors import ReasonedError
from neuralls.shared.types import AssignmentId

EXTRA_INPUT_NAMES_FIELD: Final = "extra_input_names"
"""The field of a checkpoint ref that names the dataset arrays its network takes."""


class StaleFitReason(StrEnum):
    """Why a trained model's fit record does not fit its assignment as the case declares it."""

    OTHER_DATASET = "other_dataset"
    """The record names another dataset than the one the case trains the assignment on."""
    OTHER_SPLIT = "other_split"
    """The dataset's pinned split changed since the model was fit."""
    OTHER_CHECKPOINT = "other_checkpoint"
    """The checkpoint's md5 is not the one its fit record names: another training wrote it."""
    NOT_ARCHIVED = "not_archived"
    """The checkpoint archive holds no copy with the md5 the fit record names."""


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
    """A method as it runs: its config with its trained models' inputs filled in, and its origin.

    Attributes:
        config: The configuration the method is built and recorded with.
        origin: What it is built from besides the comparison matrix.
    """

    config: PreconditionerConfig
    origin: MethodDataOrigin

    def identity(self) -> dict[str, Json]:
        """The configuration a result records: the canonical config, plus each trained model.

        A method that loads trained models also records the md5 of each checkpoint, by
        assignment, under `TRAINED_MODELS_KEY`, so a result of an older model of the same
        assignment differs from the current one.
        """
        payload = canonical_method_config(self.config)
        match self.origin:
            case CheckpointBased(models=models):
                payload[TRAINED_MODELS_KEY] = {
                    str(recorded.model.assignment): recorded.record.checkpoint.hex
                    for recorded in models
                }
            case NoFitData() | InlineFit():
                pass
            case unreachable:
                assert_never(unreachable)
        return payload

    def trained_checkpoints(self, settings: NeurallsSettings) -> TrainedCheckpoints:
        """The archived checkpoint of each trained model the method loads, for its build.

        Raises:
            ArchiveRootUnsetError: The method loads a trained model and the archive root of
                ``settings`` is unset.
        """
        match self.origin:
            case CheckpointBased(models=models):
                archive = checkpoint_archive(settings)
                return TrainedCheckpoints(
                    MappingProxyType(
                        {
                            recorded.model.assignment: archive.path(recorded.record.checkpoint)
                            for recorded in models
                        }
                    )
                )
            case NoFitData() | InlineFit():
                return NO_TRAINED_CHECKPOINTS
            case unreachable:
                assert_never(unreachable)


def resolve_method(config: PreconditionerConfig, source: MethodDataSource) -> RunnableMethod:
    """``config`` and its origin as compare builds the method and the report checks its result.

    Reads each trained model's fit record, not its checkpoint.

    Raises:
        FileNotFoundError: A trained model's fit record or its dataset's split does not exist.
        InvalidFitRecordError: A fit record is malformed.
        StaleFitRecordError: A fit record is of another dataset or split.
    """
    match source:
        case NoFitData() | InlineFit():
            return RunnableMethod(config, source)
        case Checkpoints(models=models):
            origin = CheckpointBased(tuple(recorded_model(model) for model in models))
            return RunnableMethod(_with_trained_models(config, origin), origin)
        case unreachable:
            assert_never(unreachable)


def recorded_model(model: TrainedModel) -> RecordedModel:
    """``model`` with its fit record, which must be of the model's current dataset and split.

    Raises:
        FileNotFoundError: The fit record or the dataset's split does not exist.
        InvalidFitRecordError: The fit record is malformed.
        StaleFitRecordError: The record is of another dataset (`OTHER_DATASET`) or split
            (`OTHER_SPLIT`).
    """
    record = read_fit_record(model.files.fit_record)
    if record.dataset != dataset_id_of(model.dataset_dir):
        raise StaleFitRecordError(StaleFitReason.OTHER_DATASET, model.assignment)
    if record.split_digest != content_digest(model.dataset_dir / SPLIT_FILENAME):
        raise StaleFitRecordError(StaleFitReason.OTHER_SPLIT, model.assignment)
    return RecordedModel(model, record)


def require_current_model(model: TrainedModel) -> RecordedModel:
    """`recorded_model`, with the checkpoint beside the record checked to be the one it names.

    What eval calls before it loads a checkpoint, and compare through
    `require_current_models`: the record checks the dataset and split, the checkpoint's md5
    checks that no other training wrote the file since.

    Raises:
        FileNotFoundError: The checkpoint, the fit record or the dataset's split does not exist.
        InvalidFitRecordError: The fit record is malformed.
        StaleFitRecordError: The record is of another dataset or split, or the checkpoint's
            md5 is not the record's (`OTHER_CHECKPOINT`).
    """
    recorded = recorded_model(model)
    if checkpoint_md5(model.files.checkpoint) != recorded.record.checkpoint:
        raise StaleFitRecordError(StaleFitReason.OTHER_CHECKPOINT, model.assignment)
    return recorded


def require_current_models(models: Iterable[TrainedModel], settings: NeurallsSettings) -> None:
    """`require_current_model` for each of ``models``, whose archived copy must exist too.

    What compare calls before it runs: it loads the archived copies.

    Raises:
        ArchiveRootUnsetError: There is a model to check and the archive root is unset.
        StaleFitRecordError: As `require_current_model`, or the archive of ``settings`` holds
            no copy of the recorded checkpoint (`NOT_ARCHIVED`).
        Every other error of `require_current_model`.
    """
    for model in models:
        recorded = require_current_model(model)
        if not checkpoint_archive(settings).holds(recorded.record.checkpoint):
            raise StaleFitRecordError(StaleFitReason.NOT_ARCHIVED, model.assignment)


def _with_trained_models(
    config: PreconditionerConfig, origin: CheckpointBased
) -> PreconditionerConfig:
    """``config`` with each checkpoint ref taking the extra inputs its model's training recorded."""
    if not isinstance(config, CheckpointRefBearing):
        return config
    by_assignment = {recorded.model.assignment: recorded for recorded in origin.models}
    resolved = []
    for label, ref in config.checkpoint_refs():
        if EXTRA_INPUT_NAMES_FIELD not in type(ref).model_fields:
            resolved.append((label, ref))
            continue
        names = by_assignment[ref.assignment].record.extra_feature_names
        resolved.append((label, ref.model_copy(update={EXTRA_INPUT_NAMES_FIELD: names})))
    return config.with_resolved_refs(tuple(resolved))
