"""The ``dvc.yaml`` document of a pipeline graph, as plain data for a YAML writer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import assert_never

from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import CachedOut, Out, PipelineGraph, Stage, UncachedOut
from neuralls.shared.digest import Json

_VARS = "vars"
_STAGES = "stages"
_CMD = "cmd"
_DEPS = "deps"
_PARAMS = "params"
_OUTS = "outs"
_CACHE = "cache"
_PERSIST = "persist"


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


def _stage_entry(stage: Stage) -> dict[str, Json]:
    entry: dict[str, Json] = {_CMD: stage.command_line()}
    deps: list[Json] = [dep.path.render() for dep in stage.path_deps()]
    params: list[Json] = [{dep.file.render(): list(dep.keys)} for dep in stage.params_deps()]
    outs: list[Json] = [_out_entry(out) for out in stage.outs]
    for key, values in ((_DEPS, deps), (_PARAMS, params), (_OUTS, outs)):
        if values:
            entry[key] = values
    return entry


def to_dvc_document(graph: PipelineGraph, vars_files: tuple[RepoPath, ...]) -> Mapping[str, Json]:
    """Return the ``dvc.yaml`` document of ``graph``.

    Stages keep graph order; each stage's keys are ``cmd``, ``deps``, ``params``, ``outs``, an
    empty list omitted. A params dep renders as ``{file: [keys]}``, a cached out as its path and
    an uncached out as ``{path: {cache: false, persist: true}}``.

    Args:
        graph: The pipeline.
        vars_files: Files whose values DVC interpolates (``${roots.<root>}``), in order;
            ``vars`` is omitted when there are none.

    Returns:
        The document, ready for a YAML writer.
    """
    document: dict[str, Json] = {}
    if vars_files:
        document[_VARS] = [path.render() for path in vars_files]
    document[_STAGES] = {stage.name.value: _stage_entry(stage) for stage in graph.stages}
    return document
