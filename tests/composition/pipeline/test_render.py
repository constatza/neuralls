"""The rendered ``family-*`` and ``dataset-*`` stages of in-memory configs, and the render errors."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline.code_closure import SourceTree
from neuralls.composition.pipeline.render import (
    ConflictingDatasetConfigError,
    FamilyNotRenderedError,
    FamilyOutLayoutError,
    LoadedCase,
    LoadedFamily,
    RenderedPipeline,
    UnlinkedGlobRootError,
    render_pipeline,
)
from neuralls.composition.pipeline.rules import NonHdf5DatasetError
from neuralls.composition.pipeline.runtime_versions import RuntimeVersions
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import DuplicateStageNameError, StageName
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.models.data_models import DataConfigFile, StrategyConfig

type DatasetFactory = Callable[..., DataConfigFile]
type Render = Callable[..., RenderedPipeline]

_UNCACHED = "UncachedOut"
_CACHED = "CachedOut"
_RUNTIME_VERSIONS = "pipeline/runtime-versions.toml"


def _case(name: str, *datasets: DataConfigFile) -> LoadedCase:
    return LoadedCase(RepoPath(PurePosixPath(f"configs/cases/{name}.toml")), datasets)


def _stage_tuples(rendered: RenderedPipeline) -> list[tuple[object, ...]]:
    return [
        (
            stage.name.value,
            stage.command_line(),
            tuple(dep.path.render() for dep in stage.path_deps()),
            tuple((type(out).__name__, out.render()) for out in stage.outs),
        )
        for stage in rendered.graph.stages
    ]


def _dataset_outs(dataset_id: str) -> tuple[tuple[str, str], ...]:
    return (
        (_UNCACHED, f"${{roots.processed}}/{dataset_id}/dataset.h5"),
        (_UNCACHED, f"${{roots.processed}}/{dataset_id}/split.json"),
        (_UNCACHED, f"${{roots.processed}}/{dataset_id}/manifest.json"),
        (_CACHED, f"timings/datasets/{dataset_id}.toml"),
    )


_EXPECTED_STAGES = [
    (
        "family-fam",
        "python -m neuralls stage pipeline/units/family/fam.toml",
        (
            "pipeline/units/family/fam.toml",
            "pipeline/code/family.toml",
            _RUNTIME_VERSIONS,
        ),
        ((_UNCACHED, "${roots.raw}/families/fam"),),
    ),
    (
        "dataset-cg-fam",
        "python -m neuralls stage pipeline/units/dataset/cg-fam.toml",
        (
            "pipeline/units/dataset/cg-fam.toml",
            "${roots.raw}/families/fam",
            "pipeline/code/dataset.toml",
            _RUNTIME_VERSIONS,
        ),
        _dataset_outs("cg-fam"),
    ),
    (
        "dataset-raw-mtx",
        "python -m neuralls stage pipeline/units/dataset/raw_mtx.toml",
        (
            "pipeline/units/dataset/raw_mtx.toml",
            "${roots.raw}/matrices/a.mtx",
            "pipeline/code/dataset.toml",
            _RUNTIME_VERSIONS,
        ),
        _dataset_outs("raw_mtx"),
    ),
]
_EXPECTED_UNITS = {
    "pipeline/units/family/fam.toml",
    "pipeline/units/dataset/cg-fam.toml",
    "pipeline/units/dataset/raw_mtx.toml",
}


@pytest.mark.parametrize(
    "cases",
    [
        pytest.param(lambda glob, file: (_case("one", glob, file),), id="one-case"),
        pytest.param(
            lambda glob, file: (_case("a", file, glob), _case("b", glob)),
            id="a-dataset-shared-by-two-cases-renders-once",
        ),
    ],
)
def test_render_links_a_family_glob_to_the_family_out(
    cases: Callable[[DataConfigFile, DataConfigFile], tuple[LoadedCase, ...]],
    render: Render,
    dataset: DatasetFactory,
    raw: Path,
) -> None:
    glob = dataset("cg-fam", raw / "families" / "fam" / "construction" / "*.npz")
    file = dataset("raw_mtx", raw / "matrices" / "a.mtx")

    rendered = render(*cases(glob, file))

    assert _stage_tuples(rendered) == _EXPECTED_STAGES
    assert {path.render() for path in rendered.units} == _EXPECTED_UNITS
    assert {path.render() for path in rendered.code} == {
        "pipeline/code/family.toml",
        "pipeline/code/dataset.toml",
    }


@pytest.mark.parametrize(
    ("cases", "error", "fields"),
    [
        pytest.param(
            lambda dataset, raw, processed: (
                _case("one", dataset("stray", processed / "elsewhere" / "*.npz")),
            ),
            UnlinkedGlobRootError,
            {
                "stage": StageName("dataset-stray"),
                "root": RootedPath(DataRoot.PROCESSED, PurePosixPath("elsewhere")),
            },
            id="glob-root-under-no-family-and-no-raw-root",
        ),
        pytest.param(
            lambda dataset, raw, processed: (
                _case(
                    "one",
                    dataset(
                        "own-glob",
                        raw / "a.mtx",
                        strategy=StrategyConfig(
                            name="scaled_solutions",
                            samples=1,
                            solutions_glob=str(processed / "sols" / "*.npy"),
                        ),
                    ),
                ),
            ),
            UnlinkedGlobRootError,
            {
                "stage": StageName("dataset-own-glob"),
                "root": RootedPath(DataRoot.PROCESSED, PurePosixPath("sols")),
            },
            id="a-strategy-glob-under-no-family-and-no-raw-root",
        ),
        pytest.param(
            lambda dataset, raw, processed: (
                _case("one", dataset("orphan", raw / "families" / "gone" / "held-out" / "*.npz")),
            ),
            FamilyNotRenderedError,
            {
                "stage": StageName("dataset-orphan"),
                "path": RootedPath(DataRoot.RAW, PurePosixPath("families/gone/held-out")),
            },
            id="glob-under-the-families-dir-with-no-family-config",
        ),
        pytest.param(
            lambda dataset, raw, processed: (
                _case("a", dataset("ds", raw / "a.mtx", seed=1)),
                _case("b", dataset("ds", raw / "a.mtx", seed=2)),
            ),
            ConflictingDatasetConfigError,
            {
                "dataset_id": "ds",
                "first_case": RepoPath(PurePosixPath("configs/cases/a.toml")),
                "second_case": RepoPath(PurePosixPath("configs/cases/b.toml")),
            },
            id="one-id-two-configs",
        ),
        pytest.param(
            lambda dataset, raw, processed: (
                _case("one", dataset("zarr-ds", raw / "a.mtx", dataset_format="zarr")),
            ),
            NonHdf5DatasetError,
            {"dataset_id": "zarr-ds", "dataset_format": "zarr"},
            id="non-hdf5",
        ),
        pytest.param(
            lambda dataset, raw, processed: (
                _case("one", dataset("a_b", raw / "a.mtx"), dataset("a-b", raw / "a.mtx")),
            ),
            DuplicateStageNameError,
            {"name": StageName("dataset-a-b")},
            id="two-ids-one-stage-name",
        ),
    ],
)
def test_render_rejects(
    cases: Callable[[DatasetFactory, Path, Path], tuple[LoadedCase, ...]],
    error: type[Exception],
    fields: dict[str, object],
    render: Render,
    dataset: DatasetFactory,
    raw: Path,
    processed: Path,
) -> None:
    with pytest.raises(error) as raised:
        render(*cases(dataset, raw, processed))

    assert {name: getattr(raised.value, name) for name in fields} == fields


def test_a_strategy_glob_is_a_dep_of_its_dataset_stage(
    render: Render, dataset: DatasetFactory, raw: Path
) -> None:
    config = dataset(
        "own-glob",
        raw / "a.mtx",
        strategy=StrategyConfig(
            name="scaled_solutions", samples=1, solutions_glob=str(raw / "sols" / "*.npy")
        ),
    )

    [_, stage] = render(_case("one", config)).graph.stages

    assert tuple(dep.path.render() for dep in stage.path_deps()) == (
        "pipeline/units/dataset/own-glob.toml",
        "${roots.raw}/a.mtx",
        "${roots.raw}/sols",
        "pipeline/code/dataset.toml",
        _RUNTIME_VERSIONS,
    )


def test_a_family_writing_outside_its_families_dir_is_a_render_error(
    family: LoadedFamily,
    sources: SourceTree,
    runtime: RuntimeVersions,
    roots: SymbolicRoots,
    raw: Path,
) -> None:
    config = family.config
    misplaced = LoadedFamily(
        family.path,
        config.model_copy(
            update={"output": config.output.model_copy(update={"dir": raw / "members" / "fam"})}
        ),
    )

    with pytest.raises(FamilyOutLayoutError) as raised:
        render_pipeline((), (misplaced,), sources, runtime, ("neuralls",), roots)

    assert (raised.value.out, raised.value.expected) == (
        RootedPath(DataRoot.RAW, PurePosixPath("members/fam")),
        RootedPath(DataRoot.RAW, PurePosixPath("families/fam")),
    )
