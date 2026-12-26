"""In-memory configs loaded as a symbolic load would leave them: paths under sentinel roots."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline.code_closure import (
    ModuleKind,
    SourceModule,
    SourceTree,
)
from neuralls.composition.pipeline.loaded import (
    LoadedCase,
    LoadedCheckout,
    LoadedFamily,
    LoadedJob,
)
from neuralls.composition.pipeline.operations.contract import code_entries
from neuralls.composition.pipeline.operations.registry import KINDS
from neuralls.composition.pipeline.render import RenderedPipeline, render_pipeline
from neuralls.composition.pipeline.runtime_versions import (
    PackagePin,
    ReleasePin,
    RuntimePackage,
    RuntimeVersions,
)
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.context import ConfigContext, SymbolicRoots
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    OutputConfig,
    SourceConfig,
    StrategyConfig,
)
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.settings import RootVariable

TEST_LAUNCHER = ("python", "-m", "neuralls")
_NEUTRAL_ONES = StrategyConfig(name="neutral_ones", samples=1)


@pytest.fixture
def roots() -> SymbolicRoots:
    """Sentinel roots of a checkout named only as an identifier; nothing is read under it."""
    return SymbolicRoots(Path(Path(__file__).anchor) / "checkout")


@pytest.fixture
def raw(roots: SymbolicRoots) -> Path:
    """The raw root's sentinel."""
    return roots.sentinels[RootVariable.RAW_DIR]


@pytest.fixture
def processed(roots: SymbolicRoots) -> Path:
    """The processed root's sentinel."""
    return roots.sentinels[RootVariable.PROCESSED_DIR]


@pytest.fixture
def output(roots: SymbolicRoots) -> Path:
    """The output root's sentinel."""
    return roots.sentinels[RootVariable.OUTPUT_DIR]


@pytest.fixture
def family(raw: Path) -> LoadedFamily:
    """Family ``fam`` writing its members under ``${roots.raw}/families/fam``."""
    config = FamilyConfigFile.model_validate(
        {
            "family": {
                "kind": "rotated_anisotropy",
                "side": 9,
                "eps": 1e-3,
                "angle_deg": [20.0, 40.0],
            },
            "members": {"construction_seeds": [0, 1], "held_out_seeds": [100]},
            "output": {"dir": raw / "families" / "fam"},
        }
    )
    return LoadedFamily(RepoPath(PurePosixPath("configs/families/fam.toml")), config)


@pytest.fixture
def dataset() -> Callable[..., DataConfigFile]:
    """A dataset config named ``dataset_id`` reading ``matrix_path``, with one strategy."""

    def build(
        dataset_id: str,
        matrix_path: Path,
        *,
        seed: int = 0,
        dataset_format: str = "hdf5",
        strategy: StrategyConfig = _NEUTRAL_ONES,
    ) -> DataConfigFile:
        return DataConfigFile(
            id=dataset_id,
            source=SourceConfig(matrix_path=str(matrix_path)),
            generation=GenerationConfig(seed=seed, strategy=[strategy]),
            output=OutputConfig.model_validate({"dataset_format": dataset_format}),
        )

    return build


@pytest.fixture
def case(roots: SymbolicRoots) -> Callable[..., LoadedCase]:
    """The case ``<case>/<config>`` naming ``datasets`` and ``jobs``, with the TOML tables of ``tables``."""

    def build(
        key: str,
        *datasets: DataConfigFile,
        jobs: tuple[LoadedJob, ...] = (),
        tables: Mapping[str, object] | None = None,
    ) -> LoadedCase:
        path = RepoPath(PurePosixPath("configs/cases", f"{key}.toml"))
        raw = {
            "datasets": [{"path": f"../../datasets/{dataset.id}.toml"} for dataset in datasets],
            **copy.deepcopy(dict(tables or {})),
        }
        config = parse_case_config(
            raw,
            ConfigContext(
                config_path=roots.repo_root.joinpath(*path.path.parts),
                settings=roots.settings,
                home_dir=roots.home,
            ),
            lambda source: {"id": source.stem},
        )
        return LoadedCase(path, config, datasets, jobs, ())

    return build


@pytest.fixture
def sources() -> SourceTree:
    """The modules the operations' code closures start from, empty."""
    return SourceTree(
        "neuralls",
        {
            module: SourceModule(ModuleKind.MODULE, "")
            for operation in KINDS.values()
            for module in code_entries(operation)
        },
    )


@pytest.fixture
def runtime() -> RuntimeVersions:
    """One pinned runtime package."""
    return RuntimeVersions((PackagePin(RuntimePackage.NUMPY, ReleasePin("2.3.5")),))


@pytest.fixture
def render(
    family: LoadedFamily, sources: SourceTree, runtime: RuntimeVersions, roots: SymbolicRoots
) -> Callable[..., RenderedPipeline]:
    """Render ``cases`` beside ``family`` with the test launcher."""

    def run(*cases: LoadedCase) -> RenderedPipeline:
        checkout = LoadedCheckout.of(cases, (family,), roots)
        return render_pipeline(cases, checkout, sources, runtime, TEST_LAUNCHER)

    return run
