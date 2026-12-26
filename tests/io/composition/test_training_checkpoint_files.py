"""Training finalization: the checkpoint it picks on disk and the files it writes."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
from dlkit.common.results import TrainingResult

from neuralls.composition.assignments import training
from neuralls.composition.assignments._training_artifacts import (
    REPORTED_RUN_ID_METRIC,
    MissingCheckpointError,
)
from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.composition.assignments.training import (
    PreparedTraining,
    finalize_prepared_training,
)
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, TrackedRun
from neuralls.platform.config.models.workspace import AssignmentWorkspace
from neuralls.platform.config.tracking_store import ServerStore
from neuralls.platform.storage.dataset_hold import DatasetHold
from neuralls.platform.storage.manifest import DatasetVersion
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    TrainedModelFiles,
    checkpoint_md5,
    read_fit_record,
    write_checkpoint,
)
from neuralls.platform.tracking.mlflow import MlflowRunConfig
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import DatasetId

TRACKING_STORE = ServerStore(url="http://tracking.test:5000")
"""The session's store; no test contacts it."""
TRAINED_ON = DatasetVersion(
    dataset=DatasetId("training"),
    data_digest=parse_digest("sha256:" + "d" * 64),
    split_digest=parse_digest("sha256:" + "0" * 64),
)


@pytest.fixture
def finalization_workspace(tmp_path: Path) -> AssignmentWorkspace:
    """Workspace whose checkpoint/retained directories can be populated per-test."""
    workspace = AssignmentWorkspace(
        dataset_id="dataset-1",
        run_id="workspace-run",
        root_dir=tmp_path / "ws",
        data_dir=tmp_path / "ws" / "data",
    )
    workspace.checkpoint_dir.mkdir(parents=True)
    return workspace


@pytest.fixture
def prepared(
    finalization_workspace: AssignmentWorkspace, training_presentation: TrainingPresentation
) -> PreparedTraining:
    """A prepared assignment whose job declares no extra features."""
    return PreparedTraining(
        workflow_settings=SimpleNamespace(data=None),
        run_config=MlflowRunConfig(
            experiment_name="case/config",
            name="net",
            tags={},
            workspace_root=finalization_workspace.root_dir,
        ),
        tracking_store=TRACKING_STORE,
        tmp_path=finalization_workspace.root_dir,
        workspace=finalization_workspace,
        assignment=SimpleNamespace(spec=SimpleNamespace(assignment_id="net")),
        presentation=training_presentation,
        contract=default_training_dataset_contract(),
    )


@pytest.fixture
def files(tmp_path: Path) -> TrainedModelFiles:
    """Where the assignment's checkpoint and fit record go."""
    return TrainedModelFiles(
        checkpoint=tmp_path / "output" / "models" / "net" / "model.ckpt",
        fit_record=tmp_path / "checkout" / "fits" / "net.toml",
    )


@pytest.fixture
def archive(tmp_path: Path) -> CheckpointArchive:
    """The machine's checkpoint archive."""
    return CheckpointArchive(tmp_path / "archive")


def _finalize(
    prepared: PreparedTraining,
    files: TrainedModelFiles,
    archive: CheckpointArchive,
    artifacts: Mapping[str, Path] | None = None,
) -> FitRecord:
    return finalize_prepared_training(
        prepared,
        TrainingResult(
            model_state=None,
            metrics={REPORTED_RUN_ID_METRIC: "r1"},
            artifacts=dict(artifacts or {}),
            duration_seconds=0.0,
        ),
        wall_time_s=12.5,
        trained_on=TRAINED_ON,
        files=files,
        archive=archive,
        hold=DatasetHold({}),
    )


def test_finalization_writes_the_checkpoint_its_archived_copy_and_the_fit_record_naming_it(
    prepared: PreparedTraining, files: TrainedModelFiles, archive: CheckpointArchive
) -> None:
    (prepared.workspace.checkpoint_dir / "epoch.ckpt").write_bytes(b"weights")

    record = _finalize(prepared, files, archive)

    assert record == FitRecord(
        wall_time_s=12.5,
        dataset=TRAINED_ON.dataset,
        folds=FitFolds.TRAIN_AND_VALIDATION,
        data_digest=TRAINED_ON.data_digest,
        split_digest=TRAINED_ON.split_digest,
        extra_feature_names=(),
        checkpoint=checkpoint_md5(files.checkpoint),
        tracking=TrackedRun(TRACKING_STORE.uri, "r1"),
    )
    assert (
        files.checkpoint.read_bytes(),
        archive.path(record.checkpoint).read_bytes(),
        read_fit_record(files.fit_record),
    ) == (b"weights", b"weights", record)


def test_the_reported_best_checkpoint_is_the_model_not_a_newer_file(
    prepared: PreparedTraining, files: TrainedModelFiles, archive: CheckpointArchive
) -> None:
    """The last epoch's weights are newer than the best ones, and look just as valid."""
    best, last = (prepared.workspace.checkpoint_dir / f"{name}.ckpt" for name in ("best", "last"))
    best.write_bytes(b"best weights")
    last.write_bytes(b"last weights")
    os.utime(best, (0, 0))

    _finalize(prepared, files, archive, {"last_checkpoint": last, "best_checkpoint": best})

    assert files.checkpoint.read_bytes() == b"best weights"


def test_the_record_and_archive_hold_the_jobs_own_checkpoint_when_another_checkout_trains(
    prepared: PreparedTraining,
    files: TrainedModelFiles,
    archive: CheckpointArchive,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every checkout shares ``model.ckpt``: another training may replace it at any time."""
    own = prepared.workspace.checkpoint_dir / "epoch.ckpt"
    own.write_bytes(b"weights")

    def write_then_lose_to_another_training(source: Path, destination: Path) -> None:
        write_checkpoint(source, destination)
        destination.write_bytes(b"of another checkout")

    monkeypatch.setattr(training, "write_checkpoint", write_then_lose_to_another_training)

    record = _finalize(prepared, files, archive)

    assert (record.checkpoint, archive.path(record.checkpoint).read_bytes()) == (
        checkpoint_md5(own),
        b"weights",
    )


def test_a_finalization_stopped_after_the_checkpoint_leaves_no_fit_record(
    prepared: PreparedTraining, files: TrainedModelFiles, tmp_path: Path
) -> None:
    """The old record goes before the new checkpoint, so no record names another checkpoint."""
    (prepared.workspace.checkpoint_dir / "epoch.ckpt").write_bytes(b"retrained")
    files.fit_record.parent.mkdir(parents=True)
    files.fit_record.write_text("old record", encoding="utf-8")
    unwritable = CheckpointArchive(tmp_path / "archive-is-a-file")
    unwritable.root.write_text("", encoding="utf-8")

    with pytest.raises(OSError):
        _finalize(prepared, files, unwritable)

    assert (files.checkpoint.read_bytes(), files.fit_record.exists()) == (b"retrained", False)


def test_a_job_without_a_checkpoint_writes_neither_file(
    prepared: PreparedTraining, files: TrainedModelFiles, archive: CheckpointArchive
) -> None:
    with pytest.raises(MissingCheckpointError) as missing:
        _finalize(prepared, files, archive)

    assert missing.value.checkpoint_dir == prepared.workspace.checkpoint_dir
    assert (files.checkpoint.exists(), files.fit_record.exists()) == (False, False)
