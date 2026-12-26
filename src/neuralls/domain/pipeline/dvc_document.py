"""The ``dvc.yaml`` document of a pipeline file, as plain data for a YAML writer.

A file may lie anywhere in the checkout, but each stage runs at the checkout root (``wdir``), so
commands, deps, params and outs are the same repository paths in every file.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import assert_never

from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import CachedOut, Out, PipelineFile, Stage, UncachedOut
from neuralls.shared.digest import Json

_VARS = "vars"
_STAGES = "stages"
_CMD = "cmd"
_WDIR = "wdir"
_DEPS = "deps"
_PARAMS = "params"
_OUTS = "outs"
_CACHE = "cache"
_PERSIST = "persist"
_PARENT = ".."


def _out_entry(out: Out) -> Json:
    match out:
        case CachedOut():
            return out.render()
        case UncachedOut():
            # Never cached (too large) and never deleted before a rerun: the stage overwrites
            # its files in place, because deleting a file a past run opened fails on the share.
            return {out.render(): {_CACHE: False, _PERSIST: True}}
        case unreachable:
            assert_never(unreachable)


def _checkout_from(file: RepoPath) -> PurePosixPath:
    """The checkout root as seen from the directory of ``file``: ``../..`` for ``a/b/dvc.yaml``."""
    return PurePosixPath(*(_PARENT for _ in file.path.parent.parts))


def _stage_entry(stage: Stage, wdir: str) -> dict[str, Json]:
    entry: dict[str, Json] = {_CMD: stage.command_line(), _WDIR: wdir}
    deps: list[Json] = [dep.path.render() for dep in stage.path_deps()]
    params: list[Json] = [{dep.file.render(): list(dep.keys)} for dep in stage.params_deps()]
    outs: list[Json] = [_out_entry(out) for out in stage.outs]
    for key, values in ((_DEPS, deps), (_PARAMS, params), (_OUTS, outs)):
        if values:
            entry[key] = values
    return entry


def to_dvc_document(file: PipelineFile, vars_files: tuple[RepoPath, ...]) -> Mapping[str, Json]:
    """Return the ``dvc.yaml`` document of ``file``.

    Stages keep graph order; each stage's keys are ``cmd``, ``wdir``, ``deps``, ``params``,
    ``outs``, an empty list omitted. A params dep renders as ``{file: [keys]}``, a cached out as
    its path and an uncached out as ``{path: {cache: false, persist: true}}``.

    Args:
        file: The pipeline file.
        vars_files: Files whose values DVC interpolates (``${roots.<root>}``), in order;
            ``vars`` is omitted when there are none. DVC reads them relative to the
            ``dvc.yaml``, not to ``wdir``, so each is written relative to the file.

    Returns:
        The document, ready for a YAML writer.
    """
    root = _checkout_from(file.path)
    document: dict[str, Json] = {}
    if vars_files:
        document[_VARS] = [(root / path.path).as_posix() for path in vars_files]
    document[_STAGES] = {
        stage.name.value: _stage_entry(stage, root.as_posix()) for stage in file.graph.stages
    }
    return document
