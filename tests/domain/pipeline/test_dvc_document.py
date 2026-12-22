"""The pure pipeline graph: validation of its values and its dvc.yaml document."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import PurePosixPath

import pytest

from neuralls.domain.pipeline.dvc_document import to_dvc_document
from neuralls.domain.pipeline.paths import (
    DataRoot,
    PathRejection,
    PipelinePathError,
    RepoPath,
    RootedPath,
)
from neuralls.domain.pipeline.stage import (
    CachedOut,
    DuplicateStageNameError,
    DuplicateStagePathError,
    EmptyCommandError,
    ParamsDep,
    ParamsDepError,
    PathDep,
    PipelineGraph,
    Stage,
    StageName,
    StageNameError,
    UncachedOut,
    UnsafeCommandTokenError,
)

_LAUNCHER = ("python", "-m", "neuralls")
_DATASET_UNIT = "pipeline/units/dataset/cg10-ani-64k.toml"
_COMPARE_UNIT = "pipeline/units/compare/ani-64k/default/pod-r8.toml"
_MACHINE = "pipeline/machine.yaml"


def _repo(text: str) -> RepoPath:
    return RepoPath(PurePosixPath(text))


def _processed(text: str) -> RootedPath:
    return RootedPath(DataRoot.PROCESSED, PurePosixPath(text))


@pytest.fixture
def dataset_stage() -> Stage:
    return Stage(
        name=StageName("dataset-cg10-ani-64k"),
        cmd=(*_LAUNCHER, "stage", _DATASET_UNIT),
        deps=(
            PathDep(_repo(_DATASET_UNIT)),
            PathDep(RootedPath(DataRoot.RAW, PurePosixPath("families/ani-64k/construction"))),
            ParamsDep(_repo(_MACHINE), ("machine",)),
        ),
        outs=(UncachedOut(_processed("cg10-ani-64k")),),
    )


@pytest.fixture
def compare_stage() -> Stage:
    return Stage(
        name=StageName("compare-ani-64k-default-pod-r8"),
        cmd=(*_LAUNCHER, "stage", _COMPARE_UNIT),
        deps=(PathDep(_repo(_COMPARE_UNIT)), PathDep(_processed("cg10-ani-64k/dataset.h5"))),
        outs=(CachedOut(_repo("results/ani-64k/default/pod-r8")),),
    )


@pytest.fixture
def graph(dataset_stage: Stage, compare_stage: Stage) -> PipelineGraph:
    return PipelineGraph((dataset_stage, compare_stage))


_STAGES = {
    "dataset-cg10-ani-64k": {
        "cmd": f"python -m neuralls stage {_DATASET_UNIT}",
        "deps": [_DATASET_UNIT, "${roots.raw}/families/ani-64k/construction"],
        "params": [{_MACHINE: ["machine"]}],
        "outs": [{"${roots.processed}/cg10-ani-64k": {"cache": False, "persist": True}}],
    },
    "compare-ani-64k-default-pod-r8": {
        "cmd": f"python -m neuralls stage {_COMPARE_UNIT}",
        "deps": [_COMPARE_UNIT, "${roots.processed}/cg10-ani-64k/dataset.h5"],
        "outs": ["results/ani-64k/default/pod-r8"],
    },
}


@pytest.mark.parametrize(
    ("vars_files", "expected"),
    [
        ((_repo(_MACHINE),), {"vars": [_MACHINE], "stages": _STAGES}),
        ((), {"stages": _STAGES}),
    ],
    ids=["with-vars", "without-vars"],
)
def test_graph_renders_dvc_document(
    graph: PipelineGraph, vars_files: tuple[RepoPath, ...], expected: dict[str, object]
) -> None:
    assert to_dvc_document(graph, vars_files) == expected


def _stage_with(
    *,
    cmd: tuple[str, ...] = ("neuralls",),
    deps: tuple[PathDep | ParamsDep, ...] = (),
    outs: tuple[CachedOut | UncachedOut, ...] = (),
) -> Stage:
    return Stage(StageName("s"), cmd, deps, outs)


@pytest.mark.parametrize(
    ("build", "error", "fields"),
    [
        (
            lambda: _processed("a/../b"),
            PipelinePathError,
            {"path": "a/../b", "reason": PathRejection.PARENT_SEGMENT},
        ),
        (lambda: _processed(""), PipelinePathError, {"path": ".", "reason": PathRejection.EMPTY}),
        (
            lambda: _repo("/etc/x"),
            PipelinePathError,
            {"path": "/etc/x", "reason": PathRejection.ABSOLUTE},
        ),
        (
            lambda: _repo("../outside"),
            PipelinePathError,
            {"path": "../outside", "reason": PathRejection.PARENT_SEGMENT},
        ),
        (
            lambda: _repo("configs\\a.toml"),
            PipelinePathError,
            {"path": "configs\\a.toml", "reason": PathRejection.BACKSLASH},
        ),
        (lambda: StageName("dataset/a"), StageNameError, {"text": "dataset/a"}),
        (lambda: StageName("Dataset"), StageNameError, {"text": "Dataset"}),
        (lambda: StageName(""), StageNameError, {"text": ""}),
        (lambda: StageName.sanitize("/_@"), StageNameError, {"text": "/_@"}),
        (lambda: ParamsDep(_repo(_MACHINE), ()), ParamsDepError, {"file": _repo(_MACHINE)}),
        (lambda: _stage_with(cmd=()), EmptyCommandError, {"stage": StageName("s")}),
        (
            lambda: _stage_with(cmd=("neuralls", "a b.toml")),
            UnsafeCommandTokenError,
            {"stage": StageName("s"), "token": "a b.toml"},
        ),
        (
            lambda: _stage_with(deps=(PathDep(_repo("a")),), outs=(CachedOut(_repo("a")),)),
            DuplicateStagePathError,
            {"stage": StageName("s"), "path": "a"},
        ),
        (
            lambda: PipelineGraph((_stage_with(), _stage_with())),
            DuplicateStageNameError,
            {"name": StageName("s")},
        ),
    ],
    ids=[
        "rooted-parent",
        "rooted-empty",
        "repo-absolute",
        "repo-escaping",
        "repo-backslash",
        "name-slash",
        "name-uppercase",
        "name-empty",
        "sanitized-empty",
        "params-no-keys",
        "empty-command",
        "unsafe-token",
        "dep-is-out",
        "duplicate-stage",
    ],
)
def test_invalid_values_are_rejected(
    build: Callable[[], object], error: type[ValueError], fields: dict[str, object]
) -> None:
    with pytest.raises(error) as caught:
        build()
    assert {name: getattr(caught.value, name) for name in fields} == fields


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("dataset/cg10_ANI-64k", "dataset-cg10-ani-64k"),
        ("local_sa_eta0.9", "local-sa-eta0-9"),
        ("--a  b--", "a-b"),
        ("already-valid-1", "already-valid-1"),
    ],
)
def test_sanitize_builds_stage_name(text: str, expected: str) -> None:
    assert StageName.sanitize(text) == StageName(expected)
