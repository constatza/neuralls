"""``neuralls pipeline adopt`` writes a dataset's timing from its files alone."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline.adopt import (
    Adoption,
    DatasetStage,
    TimingWritten,
    adopt_stages,
)
from neuralls.domain.pipeline.machine import MachineRoots, RootSpelling
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.storage.generation_timing import (
    GenerationTiming,
    UnrecordedGeneration,
    dataset_timing_location,
    read_dataset_timing,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId

DATASET = "cg10-ani-64k"
STAGE = StageName(f"dataset-{DATASET}")
TIMING = RepoPath(dataset_timing_location(DatasetId(DATASET)))
DATASET_FILES = ("dataset.h5", "split.json")
OLD_TIMING_FIELDS = {"generation_duration_seconds": 12.5, "generation_peak_memory_bytes": 4096}


@pytest.fixture
def roots(tmp_path: Path) -> MachineRoots:
    return MachineRoots(
        raw=RootSpelling.of(tmp_path / "raw"),
        processed=RootSpelling.of(tmp_path / "processed"),
        output=RootSpelling.of(tmp_path / "output"),
    )


@pytest.fixture
def checkout(tmp_path: Path) -> CheckoutRoot:
    return CheckoutRoot(tmp_path / "checkout")


@pytest.fixture
def manifest_path(tmp_path: Path) -> Path:
    return tmp_path / "processed" / DATASET / DATASET_MANIFEST_FILENAME


@pytest.fixture
def generated_dataset(manifest_path: Path) -> Callable[[dict[str, object]], DatasetStage]:
    """A generated dataset whose manifest holds ``manifest``, and its stage."""

    def generate(manifest: dict[str, object]) -> DatasetStage:
        manifest_path.parent.mkdir(parents=True)
        for name in DATASET_FILES:
            (manifest_path.parent / name).write_bytes(b"")
        manifest_path.write_text(json.dumps({"format": "hdf5", **manifest}), encoding="utf-8")
        outs = tuple(
            RootedPath(DataRoot.PROCESSED, PurePosixPath(DATASET, name))
            for name in (*DATASET_FILES, DATASET_MANIFEST_FILENAME)
        )
        return DatasetStage(STAGE, outs, outs[-1], TIMING)

    return generate


@pytest.mark.parametrize(
    ("manifest", "expected"),
    [
        pytest.param(
            OLD_TIMING_FIELDS, lambda _: ResourceUsage(12.5, 4096), id="old-manifest-timing"
        ),
        pytest.param(
            {},
            lambda manifest: UnrecordedGeneration(f"'{manifest}' records no generation timing"),
            id="no-timing",
        ),
    ],
)
def test_adopt_writes_the_manifest_timing_or_an_unrecorded_one(
    generated_dataset: Callable[[dict[str, object]], DatasetStage],
    checkout: CheckoutRoot,
    roots: MachineRoots,
    manifest_path: Path,
    manifest: dict[str, object],
    expected: Callable[[Path], GenerationTiming],
) -> None:
    stage = generated_dataset(manifest)
    timing = expected(manifest_path)

    adoption = adopt_stages((stage,), checkout, roots)

    assert adoption == Adoption((TimingWritten(STAGE, TIMING, timing),))
    assert adoption.commit_targets() == (STAGE,)
    assert read_dataset_timing(checkout.path.joinpath(*TIMING.path.parts)) == timing
