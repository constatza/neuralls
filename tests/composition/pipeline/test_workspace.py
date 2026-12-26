"""``neuralls pipeline render [--check]`` against a checkout held in memory."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PurePosixPath

from neuralls.composition.pipeline.loaded import LoadedCase
from neuralls.composition.pipeline.render import RenderedPipeline
from neuralls.composition.pipeline.workspace import (
    WorkspaceDiff,
    check_workspace,
    pipeline_files,
    write_workspace,
)
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.models.data_models import DataConfigFile
from tests.fakes.pipeline_workspace import InMemoryPipelineWorkspace

_DVC_FILE = RepoPath(PurePosixPath("pipeline/data/dvc.yaml"))
_LOCK = RepoPath(PurePosixPath("pipeline/data/dvc.lock"))
_FAMILY_UNIT = RepoPath(PurePosixPath("pipeline/data/units/family/fam.toml"))
_STALE = tuple(
    RepoPath(PurePosixPath(path))
    for path in (
        "pipeline/data/units/dataset/dropped.toml",
        "pipeline/experiments/dropped/case/dvc.lock",
        "pipeline/experiments/dropped/case/dvc.yaml",
        "pipeline/experiments/dropped/case/units/report.toml",
    )
)
"""A dropped dataset's unit, and what a deleted case leaves, its lock included."""
_UNMANAGED = RepoPath(PurePosixPath("pipeline/notes.txt"))


def test_check_lists_changed_added_and_stale_files_and_render_fixes_them(
    render: Callable[..., RenderedPipeline],
    case: Callable[..., LoadedCase],
    dataset: Callable[..., DataConfigFile],
    raw: Path,
) -> None:
    """The lock beside a rendered ``dvc.yaml`` is DVC's record of a run, so it is kept."""
    rendered = render(case("toy/one", dataset("ds", raw / "a.mtx")))
    committed = {
        path: text for path, text in pipeline_files(rendered).items() if path != _FAMILY_UNIT
    }
    kept = {_LOCK: "schema: '2.0'\n", _UNMANAGED: "kept"}
    committed |= {_DVC_FILE: "stages: {}\n", **dict.fromkeys(_STALE, "dropped"), **kept}
    workspace = InMemoryPipelineWorkspace(dict(committed))
    expected = WorkspaceDiff(changed=(_DVC_FILE,), added=(_FAMILY_UNIT,), stale=_STALE)

    assert check_workspace(rendered, workspace) == expected
    assert workspace.files == committed
    assert write_workspace(rendered, workspace) == expected
    assert workspace.files == pipeline_files(rendered) | kept
    assert check_workspace(rendered, workspace).is_clean
