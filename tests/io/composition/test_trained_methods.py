"""A method loading a trained model runs it from its fit record, refused when the record is stale."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.comparison.method_data_origin import Checkpoints, TrainedModel
from neuralls.composition.comparison.trained_methods import (
    StaleFitReason,
    StaleFitRecordError,
    resolve_method,
)
from neuralls.domain.solver.models.cost import FitFolds, FitRecord, Untracked
from neuralls.platform.config.models.preconditioner import NeuralPreconditionerConfig
from neuralls.platform.storage.trained_model import TrainedModelFiles, write_fit_record
from neuralls.shared.digest import content_digest
from neuralls.shared.types import AssignmentId, DatasetId

NET = AssignmentId("net")


@pytest.fixture
def model(tmp_path: Path) -> TrainedModel:
    """``net``, trained on ``training`` whose pinned split is on disk."""
    dataset_dir = tmp_path / "processed" / "training"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "split.json").write_text('{"train": [0]}', encoding="utf-8")
    files = TrainedModelFiles(tmp_path / "models" / "model.ckpt", tmp_path / "fits" / "net.toml")
    return TrainedModel(NET, files, dataset_dir)


def _record(model: TrainedModel, *, dataset: str = "training") -> None:
    split_file = model.dataset_dir / "split.json"
    write_fit_record(
        model.files.fit_record,
        FitRecord(
            wall_time_s=12.5,
            dataset=DatasetId(dataset),
            folds=FitFolds.TRAIN_AND_VALIDATION,
            split_digest=content_digest(split_file),
            extra_feature_names=(),
            tracking=Untracked(),
        ),
    )


def test_a_current_record_points_the_method_at_its_checkpoint(model: TrainedModel) -> None:
    _record(model)

    runnable = resolve_method(NeuralPreconditionerConfig(assignment=NET), Checkpoints((model,)))

    assert runnable.config == NeuralPreconditionerConfig(
        assignment=NET, resolved_checkpoint_path=model.files.checkpoint
    )


@pytest.mark.parametrize(
    ("dataset", "split_after_fit", "reason"),
    [
        ("elsewhere", None, StaleFitReason.OTHER_DATASET),
        ("training", '{"train": [1]}', StaleFitReason.OTHER_SPLIT),
    ],
    ids=["other-dataset", "regenerated-split"],
)
def test_a_stale_record_is_refused_naming_its_assignment(
    model: TrainedModel, dataset: str, split_after_fit: str | None, reason: StaleFitReason
) -> None:
    _record(model, dataset=dataset)
    if split_after_fit is not None:
        (model.dataset_dir / "split.json").write_text(split_after_fit, encoding="utf-8")

    with pytest.raises(StaleFitRecordError) as stale:
        resolve_method(NeuralPreconditionerConfig(assignment=NET), Checkpoints((model,)))

    assert (stale.value.reason, stale.value.assignment) == (reason, NET)
