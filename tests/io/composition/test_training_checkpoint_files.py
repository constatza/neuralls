"""Training finalization: the checkpoint it picks on disk and the files it writes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from dlkit.common.results import TrainingResult

from neuralls.composition.assignments._training_artifacts import (
    BEST_CHECKPOINT_ARTIFACT_KEY,
    LAST_CHECKPOINT_ARTIFACT_KEY,
    REPORTED_RUN_ID_METRIC,
    RETAINED_CHECKPOINTS_DIR_NAME,
    MissingCheckpointError,
    _resolve_local_training_checkpoint,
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
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    TrainedModelFiles,
    checkpoint_md5,
    read_fit_record,
)
from neuralls.platform.tracking.mlflow import MlflowRunConfig
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import DatasetId

TRACKING_STORE = ServerStore(url="http://tracking.test:5000")
"""The session's store; no test contacts it."""
SPLIT_DIGEST = parse_digest("sha256:" + "0" * 64)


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


def _candidate_paths(tmp_path: Path, workspace: AssignmentWorkspace) -> dict[str, Path]:
    """Every place a local training checkpoint may sit, by name."""
    return {
        "direct": tmp_path / "direct.ckpt",
        "best": tmp_path / "best.ckpt",
        "last": tmp_path / "last.ckpt",
        "workspace": workspace.checkpoint_dir / "epoch.ckpt",
        "retained": workspace.root_dir / RETAINED_CHECKPOINTS_DIR_NAME / "retained.ckpt",
    }


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (("direct", "best", "last", "workspace", "retained"), "direct"),
        (("best", "last", "workspace"), "best"),
        (("last", "workspace"), "last"),
        (("workspace", "retained"), "workspace"),
        (("retained",), "retained"),
    ],
    ids=[
        "own-checkpoint-path-first",
        "missing-own-path-skipped-best-before-last",
        "last-artifact",
        "workspace-checkpoint-dir",
        "retained-checkpoints-dir",
    ],
)
def test_resolve_local_checkpoint_takes_the_first_existing_candidate_in_priority_order(
    finalization_workspace: AssignmentWorkspace,
    tmp_path: Path,
    written: tuple[str, ...],
    expected: str,
) -> None:
    """The result's own path, then best, last, the workspace dir and the retained dir."""
    candidates = _candidate_paths(tmp_path, finalization_workspace)
    for name in written:
        candidates[name].parent.mkdir(parents=True, exist_ok=True)
        candidates[name].write_text(name, encoding="utf-8")

    resolved = _resolve_local_training_checkpoint(
        training_result=SimpleNamespace(
            checkpoint_path=candidates["direct"],
            artifacts={
                BEST_CHECKPOINT_ARTIFACT_KEY: candidates["best"],
                LAST_CHECKPOINT_ARTIFACT_KEY: candidates["last"],
            },
        ),
        workspace=finalization_workspace,
    )

    assert resolved == candidates[expected]


def test_resolve_local_checkpoint_returns_none_when_nothing_exists_locally(
    finalization_workspace: AssignmentWorkspace,
) -> None:
    """No candidate on disk resolves to None rather than raising."""
    resolved = _resolve_local_training_checkpoint(
        training_result=SimpleNamespace(checkpoint_path=None, artifacts=None),
        workspace=finalization_workspace,
    )

    assert resolved is None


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
    prepared: PreparedTraining, files: TrainedModelFiles, archive: CheckpointArchive
) -> FitRecord:
    return finalize_prepared_training(
        prepared,
        TrainingResult(
            model_state=None,
            metrics={REPORTED_RUN_ID_METRIC: "r1"},
            artifacts={},
            duration_seconds=0.0,
        ),
        wall_time_s=12.5,
        dataset=DatasetId("training"),
        split_digest=SPLIT_DIGEST,
        files=files,
        archive=archive,
    )


def test_finalization_writes_the_checkpoint_its_archived_copy_and_the_fit_record_naming_it(
    prepared: PreparedTraining, files: TrainedModelFiles, archive: CheckpointArchive
) -> None:
    (prepared.workspace.checkpoint_dir / "epoch.ckpt").write_bytes(b"weights")

    record = _finalize(prepared, files, archive)

    assert record == FitRecord(
        wall_time_s=12.5,
        dataset=DatasetId("training"),
        folds=FitFolds.TRAIN_AND_VALIDATION,
        split_digest=SPLIT_DIGEST,
        extra_feature_names=(),
        checkpoint=checkpoint_md5(files.checkpoint),
        tracking=TrackedRun(TRACKING_STORE.uri, "r1"),
    )
    assert (
        files.checkpoint.read_bytes(),
        archive.path(record.checkpoint).read_bytes(),
        read_fit_record(files.fit_record),
    ) == (b"weights", b"weights", record)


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
