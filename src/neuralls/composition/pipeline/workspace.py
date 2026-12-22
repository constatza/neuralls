"""Write a rendered pipeline into the checkout, or check that the checkout already holds it.

The render owns ``dvc.yaml``, ``pipeline/runtime-versions.toml`` and every file under
``pipeline/units`` and ``pipeline/code``: a file there that the render no longer produces is
stale (a dataset no case names any more) and is deleted, since DVC would otherwise keep a unit
no stage reads. ``check_workspace`` compares without writing, so CI and the pre-commit hook can
fail on a committed pipeline that differs from a fresh render.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

import tomli_w
import yaml

from neuralls.composition.pipeline.layout import (
    CODE_DIR,
    DVC_FILE,
    MACHINE_VARS_FILE,
    RUNTIME_VERSIONS_FILE,
    UNITS_DIR,
)
from neuralls.composition.pipeline.render import RenderedPipeline
from neuralls.domain.pipeline.dvc_document import to_dvc_document
from neuralls.domain.pipeline.paths import RepoPath

_RENDERED_HEADER: Final = (
    "# Rendered by `neuralls pipeline render`; edit the configs, not this file.\n"
)
_MANAGED_DIRS: Final = (UNITS_DIR, CODE_DIR)
"""Directories whose every file the render produces; any other file there is stale."""
_YAML_WIDTH: Final = 1 << 16
"""Wider than any ``dvc.yaml`` line, so a long command or path is never folded onto two lines."""


class PipelineWorkspace(Protocol):
    """The checkout's files, as the pipeline render reads and writes them."""

    def read(self, path: RepoPath) -> str | None:
        """The text of the file at ``path``; None when there is no such file."""
        ...

    def write(self, path: RepoPath, text: str) -> None:
        """Write ``text`` to ``path``, creating its directory."""
        ...

    def delete(self, path: RepoPath) -> None:
        """Delete the file at ``path``."""
        ...

    def files_under(self, directory: RepoPath) -> tuple[RepoPath, ...]:
        """Every file below ``directory``, sorted; empty when it does not exist."""
        ...


@dataclass(frozen=True, slots=True)
class WorkspaceDiff:
    """How the checkout differs from a render.

    Attributes:
        changed: Files whose text differs from the render's.
        added: Files the render produces that the checkout lacks.
        stale: Files in a rendered directory that the render no longer produces.
    """

    changed: tuple[RepoPath, ...]
    added: tuple[RepoPath, ...]
    stale: tuple[RepoPath, ...]

    @property
    def is_clean(self) -> bool:
        """Whether the checkout holds exactly the render."""
        return not (self.changed or self.added or self.stale)


def _toml(document: Mapping[str, object]) -> str:
    return tomli_w.dumps(document)


def _yaml(document: Mapping[str, object]) -> str:
    return yaml.safe_dump(
        dict(document), sort_keys=False, default_flow_style=False, width=_YAML_WIDTH
    )


def pipeline_files(rendered: RenderedPipeline) -> dict[RepoPath, str]:
    """The text of every file ``rendered`` puts in the checkout.

    ``dvc.yaml`` reads each machine's data roots from the git-ignored ``pipeline/machine.yaml``.
    """
    files = {
        DVC_FILE: _RENDERED_HEADER + _yaml(to_dvc_document(rendered.graph, (MACHINE_VARS_FILE,))),
        RUNTIME_VERSIONS_FILE: _RENDERED_HEADER + _toml(rendered.runtime_versions),
    }
    for path, document in {**rendered.code, **rendered.units}.items():
        files[path] = _RENDERED_HEADER + _toml(document)
    return files


def diff_workspace(files: Mapping[RepoPath, str], workspace: PipelineWorkspace) -> WorkspaceDiff:
    """How ``workspace`` differs from ``files``, each list sorted."""
    changed: list[RepoPath] = []
    added: list[RepoPath] = []
    for path, text in files.items():
        match workspace.read(path):
            case None:
                added.append(path)
            case current if current != text:
                changed.append(path)
            case _:
                pass
    stale = [
        path
        for directory in _MANAGED_DIRS
        for path in workspace.files_under(directory)
        if path not in files
    ]
    return WorkspaceDiff(
        changed=tuple(sorted(changed, key=RepoPath.render)),
        added=tuple(sorted(added, key=RepoPath.render)),
        stale=tuple(sorted(stale, key=RepoPath.render)),
    )


def check_workspace(rendered: RenderedPipeline, workspace: PipelineWorkspace) -> WorkspaceDiff:
    """How ``workspace`` differs from ``rendered``; writes nothing."""
    return diff_workspace(pipeline_files(rendered), workspace)


def write_workspace(rendered: RenderedPipeline, workspace: PipelineWorkspace) -> WorkspaceDiff:
    """Make ``workspace`` hold exactly ``rendered``; return what it changed."""
    files = pipeline_files(rendered)
    diff = diff_workspace(files, workspace)
    for path in (*diff.changed, *diff.added):
        workspace.write(path, files[path])
    for path in diff.stale:
        workspace.delete(path)
    return diff
