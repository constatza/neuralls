"""``neuralls pipeline render [--check]`` against a checkout held in memory."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PurePosixPath

from neuralls.composition.pipeline.render import LoadedCase, NoComparison, RenderedPipeline
from neuralls.composition.pipeline.workspace import (
    WorkspaceDiff,
    check_workspace,
    pipeline_files,
    write_workspace,
)
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.models.data_models import DataConfigFile
from tests.fakes.pipeline_workspace import InMemoryPipelineWorkspace

_DVC_FILE = RepoPath(PurePosixPath("dvc.yaml"))
_FAMILY_UNIT = RepoPath(PurePosixPath("pipeline/units/family/fam.toml"))
_STALE_UNIT = RepoPath(PurePosixPath("pipeline/units/dataset/dropped.toml"))
_UNMANAGED = RepoPath(PurePosixPath("pipeline/notes.txt"))


def test_check_lists_changed_added_and_stale_files_and_render_fixes_them(
    render: Callable[..., RenderedPipeline],
    dataset: Callable[..., DataConfigFile],
    raw: Path,
) -> None:
    rendered = render(
        LoadedCase(
            RepoPath(PurePosixPath("configs/cases/one.toml")),
            (dataset("ds", raw / "a.mtx"),),
            NoComparison(),
            (),
            (),
        )
    )
    committed = {
        path: text for path, text in pipeline_files(rendered).items() if path != _FAMILY_UNIT
    }
    committed |= {_DVC_FILE: "stages: {}\n", _STALE_UNIT: "id = 'dropped'\n", _UNMANAGED: "kept"}
    workspace = InMemoryPipelineWorkspace(dict(committed))
    expected = WorkspaceDiff(changed=(_DVC_FILE,), added=(_FAMILY_UNIT,), stale=(_STALE_UNIT,))

    assert check_workspace(rendered, workspace) == expected
    assert workspace.files == committed
    assert write_workspace(rendered, workspace) == expected
    assert workspace.files == pipeline_files(rendered) | {_UNMANAGED: "kept"}
    assert check_workspace(rendered, workspace).is_clean
