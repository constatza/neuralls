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
from neuralls.domain.pipeline.operation import TRAIN
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.preconditioner import NeuralPreconditionerConfig
from neuralls.platform.config.pipeline_files import subject_address
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.benchmark_events import TRAINED_MODELS_KEY
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    TrainedModelFiles,
    checkpoint_md5,
    write_fit_record,
)
from neuralls.shared.digest import Digest, content_digest, parse_digest
from neuralls.shared.types import AssignmentId, DatasetId
from tests.dataset_support import write_stamped_manifest

NET = AssignmentId("net")
TRAIN_STAGE = subject_address(CaseConfigKey("case", "config"), TRAIN, "net")
DATA = parse_digest("sha256:" + "d" * 64)
OTHER_DATA = parse_digest("sha256:" + "e" * 64)


@pytest.fixture
def model(tmp_path: Path, dataset_presentation: DatasetPresentation) -> TrainedModel:
    """``net``, trained on ``training`` whose manifest, split and checkpoint are on disk."""
    dataset_dir = tmp_path / "processed" / "training"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "split.json").write_text('{"train": [0]}', encoding="utf-8")
    write_stamped_manifest(dataset_dir, dataset_presentation, DATA)
    files = TrainedModelFiles(tmp_path / "models" / "model.ckpt", tmp_path / "fits" / "net.toml")
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"weights")
    return TrainedModel(NET, files, dataset_dir, TRAIN_STAGE)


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
            data_digest=DATA,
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
    ("dataset", "data_after_fit", "split_after_fit", "checkpoint_after_fit", "reason"),
    [
        ("elsewhere", DATA, None, None, StaleFitReason.OTHER_DATASET),
        ("training", OTHER_DATA, None, None, StaleFitReason.OTHER_DATA),
        ("training", DATA, '{"train": [1]}', None, StaleFitReason.OTHER_SPLIT),
        ("training", DATA, None, b"retrained", StaleFitReason.OTHER_CHECKPOINT),
    ],
    ids=["other-dataset", "regenerated-data", "regenerated-split", "overwritten-checkpoint"],
)
def test_a_stale_model_is_refused_naming_its_train_stage(
    model: TrainedModel,
    settings: NeurallsSettings,
    dataset_presentation: DatasetPresentation,
    dataset: str,
    data_after_fit: Digest,
    split_after_fit: str | None,
    checkpoint_after_fit: bytes | None,
    reason: StaleFitReason,
) -> None:
    _record(model, dataset=dataset)
    _archive(model, settings)
    write_stamped_manifest(model.dataset_dir, dataset_presentation, data_after_fit)
    if split_after_fit is not None:
        (model.dataset_dir / "split.json").write_text(split_after_fit, encoding="utf-8")
    if checkpoint_after_fit is not None:
        model.files.checkpoint.write_bytes(checkpoint_after_fit)

    with pytest.raises(StaleFitRecordError) as stale:
        require_current_models([model], settings)

    assert (stale.value.reason, stale.value.assignment, stale.value.train_stage) == (
        reason,
        NET,
        TRAIN_STAGE,
    )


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
