"""A method loading a trained model runs it from its fit record, refused when the record is stale."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.comparison.method_data_origin import Checkpoints, TrainedModel
from neuralls.composition.comparison.models import canonical_method_config
from neuralls.composition.comparison.trained_methods import (
    StaleFitReason,
    StaleFitRecordError,
    require_current_models,
    resolve_method,
)
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
from neuralls.platform.config.models.preconditioner import NeuralPreconditionerConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.benchmark_events import TRAINED_MODELS_KEY
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    TrainedModelFiles,
    checkpoint_md5,
    write_fit_record,
)
from neuralls.shared.digest import content_digest
from neuralls.shared.types import AssignmentId, DatasetId

NET = AssignmentId("net")


@pytest.fixture
def model(tmp_path: Path) -> TrainedModel:
    """``net``, trained on ``training`` whose pinned split and checkpoint are on disk."""
    dataset_dir = tmp_path / "processed" / "training"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "split.json").write_text('{"train": [0]}', encoding="utf-8")
    files = TrainedModelFiles(tmp_path / "models" / "model.ckpt", tmp_path / "fits" / "net.toml")
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"weights")
    return TrainedModel(NET, files, dataset_dir)


@pytest.fixture
def settings(tmp_path: Path, neuralls_settings: NeurallsSettings) -> NeurallsSettings:
    """Settings whose checkpoint archive is empty."""
    return neuralls_settings.model_copy(update={"archive_dir": tmp_path / "archive"})


def _archive(model: TrainedModel, settings: NeurallsSettings) -> Path:
    """Archive the model's checkpoint; return its archived path."""
    assert settings.archive_dir is not None
    return CheckpointArchive(settings.archive_dir).keep(
        model.files.checkpoint, checkpoint_md5(model.files.checkpoint)
    )


def _record(
    model: TrainedModel, *, dataset: str = "training", extra_feature_names: tuple[str, ...] = ()
) -> None:
    write_fit_record(
        model.files.fit_record,
        FitRecord(
            wall_time_s=12.5,
            dataset=DatasetId(dataset),
            folds=FitFolds.TRAIN_AND_VALIDATION,
            split_digest=content_digest(model.dataset_dir / "split.json"),
            extra_feature_names=extra_feature_names,
            checkpoint=checkpoint_md5(model.files.checkpoint),
            tracking=Untracked(),
        ),
    )


@pytest.mark.parametrize("extra_feature_names", [("params",)], ids=["extra-input"])
def test_a_current_record_builds_the_method_from_its_archived_checkpoint_and_names_its_md5(
    model: TrainedModel, settings: NeurallsSettings, extra_feature_names: tuple[str, ...]
) -> None:
    _record(model, extra_feature_names=extra_feature_names)
    archived = _archive(model, settings)
    ref = NeuralPreconditionerConfig(assignment=NET)

    runnable = resolve_method(ref, Checkpoints((model,)))

    expected = NeuralPreconditionerConfig(assignment=NET, extra_input_names=extra_feature_names)
    assert (
        runnable.config,
        runnable.trained_checkpoints(settings).of(ref),
        runnable.identity(),
    ) == (
        expected,
        archived,
        {
            **canonical_method_config(expected),
            TRAINED_MODELS_KEY: {NET: checkpoint_md5(model.files.checkpoint).hex},
        },
    )


@pytest.mark.parametrize(
    ("dataset", "split_after_fit", "checkpoint_after_fit", "reason"),
    [
        ("elsewhere", None, None, StaleFitReason.OTHER_DATASET),
        ("training", '{"train": [1]}', None, StaleFitReason.OTHER_SPLIT),
        ("training", None, b"retrained", StaleFitReason.OTHER_CHECKPOINT),
    ],
    ids=["other-dataset", "regenerated-split", "overwritten-checkpoint"],
)
def test_a_stale_model_is_refused_naming_its_assignment(
    model: TrainedModel,
    settings: NeurallsSettings,
    dataset: str,
    split_after_fit: str | None,
    checkpoint_after_fit: bytes | None,
    reason: StaleFitReason,
) -> None:
    _record(model, dataset=dataset)
    _archive(model, settings)
    if split_after_fit is not None:
        (model.dataset_dir / "split.json").write_text(split_after_fit, encoding="utf-8")
    if checkpoint_after_fit is not None:
        model.files.checkpoint.write_bytes(checkpoint_after_fit)

    with pytest.raises(StaleFitRecordError) as stale:
        require_current_models([model], settings)

    assert (stale.value.reason, stale.value.assignment) == (reason, NET)


@pytest.mark.parametrize("archived_bytes", [None, b"of another model"], ids=["missing", "wrong"])
def test_a_model_without_its_archived_copy_is_refused(
    model: TrainedModel, settings: NeurallsSettings, archived_bytes: bytes | None
) -> None:
    _record(model)
    if archived_bytes is not None:
        _archive(model, settings).write_bytes(archived_bytes)

    with pytest.raises(StaleFitRecordError) as stale:
        require_current_models([model], settings)

    assert (stale.value.reason, stale.value.assignment) == (StaleFitReason.NOT_ARCHIVED, NET)
