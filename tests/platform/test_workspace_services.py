"""Tests for WorkspaceFactory (configuration/services.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.storage.workspaces import WorkspaceFactory


@pytest.fixture
def factory(tmp_path: Path) -> WorkspaceFactory:
    """Create a WorkspaceFactory with temp directories."""
    output_root = tmp_path / "output"
    processed_root = tmp_path / "processed"

    output_root.mkdir()
    processed_root.mkdir()

    return WorkspaceFactory(
        output_root=output_root,
        processed_root=processed_root,
    )


def test_workspace_lays_out_and_creates_its_directories_idempotently(
    factory: WorkspaceFactory,
) -> None:
    """A workspace sits at output_root/dataset/run, its data at processed_root/dataset."""
    workspace = factory.create("my-dataset", "my-model")
    again = factory.create("my-dataset", "my-model")

    expected_root = factory.output_root / "my-dataset" / "my-model"
    layout = {
        "root": workspace.root_dir,
        "data": workspace.data_dir,
        "checkpoints": workspace.checkpoint_dir,
        "figures": workspace.figures_dir,
        "predictions": workspace.predictions_dir,
    }
    assert layout == {
        "root": expected_root,
        "data": factory.processed_root / "my-dataset",
        "checkpoints": expected_root / "checkpoints",
        "figures": expected_root / "figures",
        "predictions": expected_root / "predictions",
    }
    assert (again.root_dir, again.data_dir) == (workspace.root_dir, workspace.data_dir)
    assert all(
        path.is_dir()
        for path in (
            again.checkpoint_dir,
            again.figures_dir,
            again.predictions_dir,
            again.data_dir,
        )
    )
