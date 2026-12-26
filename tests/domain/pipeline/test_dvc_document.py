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
    ParamsDep,
    PathDep,
    PipelineFile,
    PipelineGraph,
    Stage,
    StageName,
    StageNameError,
    UncachedOut,
)

_LAUNCHER = ("python", "-m", "neuralls")
_DATASET_UNIT = "pipeline/data/units/dataset/cg10-ani-64k.toml"
_COMPARE_UNIT = "pipeline/experiments/ani-64k/default/units/compare/pod-r8.toml"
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
        name=StageName("compare-pod-r8"),
        cmd=(*_LAUNCHER, "stage", _COMPARE_UNIT),
        deps=(PathDep(_repo(_COMPARE_UNIT)), PathDep(_processed("cg10-ani-64k/dataset.h5"))),
        outs=(CachedOut(_repo("results/ani-64k/default/compare/pod-r8")),),
    )


@pytest.fixture
def graph(dataset_stage: Stage, compare_stage: Stage) -> PipelineGraph:
    return PipelineGraph((dataset_stage, compare_stage))


_STAGES = {
    "dataset-cg10-ani-64k": {
        "cmd": f"python -m neuralls stage {_DATASET_UNIT}",
        "wdir": "../..",
        "deps": [_DATASET_UNIT, "${roots.raw}/families/ani-64k/construction"],
        "params": [{_MACHINE: ["machine"]}],
        "outs": [{"${roots.processed}/cg10-ani-64k": {"cache": False, "persist": True}}],
    },
    "compare-pod-r8": {
        "cmd": f"python -m neuralls stage {_COMPARE_UNIT}",
        "wdir": "../..",
        "deps": [_COMPARE_UNIT, "${roots.processed}/cg10-ani-64k/dataset.h5"],
        "outs": ["results/ani-64k/default/compare/pod-r8"],
    },
}


def test_a_file_below_the_root_runs_its_stages_at_the_root(graph: PipelineGraph) -> None:
    """DVC reads ``vars`` relative to the ``dvc.yaml`` and every other path relative to ``wdir``."""
    file = PipelineFile(_repo("pipeline/data/dvc.yaml"), graph)

    assert to_dvc_document(file, (_repo(_MACHINE),)) == {
        "vars": [f"../../{_MACHINE}"],
        "stages": _STAGES,
    }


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
        (
            lambda: _repo("configs\\a.toml"),
            PipelinePathError,
            {"path": "configs\\a.toml", "reason": PathRejection.BACKSLASH},
        ),
        (lambda: StageName("Dataset"), StageNameError, {"text": "Dataset"}),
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
    ids=["rooted-parent", "repo-backslash", "name-uppercase", "dep-is-out", "duplicate-stage"],
)
def test_invalid_values_are_rejected(
    build: Callable[[], object], error: type[ValueError], fields: dict[str, object]
) -> None:
    with pytest.raises(error) as caught:
        build()
    assert {name: getattr(caught.value, name) for name in fields} == fields


def test_sanitize_builds_stage_name() -> None:
    texts = ("dataset/cg10_ANI-64k", "local_sa_eta0.9", "--a  b--", "already-valid-1")
    assert [StageName.sanitize(text) for text in texts] == [
        StageName("dataset-cg10-ani-64k"),
        StageName("local-sa-eta0-9"),
        StageName("a-b"),
        StageName("already-valid-1"),
    ]
