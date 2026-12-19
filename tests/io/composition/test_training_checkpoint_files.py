"""Training checkpoint resolution picks the right checkpoint file on disk."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from neuralls.composition.assignments._training_artifacts import (
    BEST_CHECKPOINT_ARTIFACT_KEY,
    LAST_CHECKPOINT_ARTIFACT_KEY,
    RETAINED_CHECKPOINTS_DIR_NAME,
    _resolve_local_training_checkpoint,
)
from neuralls.composition.assignments.training import _resolve_training_checkpoint
from neuralls.platform.config.models.workspace import AssignmentWorkspace
from tests.fakes.checkpoint_lease_manager import CheckpointLeaseManager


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


def test_resolve_training_checkpoint_leases_mlflow_artifacts(
    tmp_path: Path, finalization_workspace: AssignmentWorkspace
) -> None:
    """MLflow fallback checkpoint resolution must not create workspace downloads."""
    workspace = finalization_workspace
    training_result = SimpleNamespace(checkpoint_path=None, artifacts={})
    checkpoint_root = tmp_path / "mlflow-artifacts" / "checkpoints"
    checkpoint_root.mkdir(parents=True)
    resolved_checkpoint = checkpoint_root / "model.ckpt"
    resolved_checkpoint.write_text("checkpoint", encoding="utf-8")
    artifact_leases = CheckpointLeaseManager(checkpoint_root)

    with patch(
        "neuralls.composition.assignments._training_artifacts.get_latest_checkpoint",
        return_value=None,
    ):
        resolved = _resolve_training_checkpoint(
            training_result=training_result,
            workspace=workspace,
            run_id="run-1",
            artifact_leases=artifact_leases,
        )

    assert resolved == resolved_checkpoint
    assert artifact_leases.dir_calls == [("run-1", "checkpoints")]
    assert not (workspace.root_dir / "mlflow-downloads").exists()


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
