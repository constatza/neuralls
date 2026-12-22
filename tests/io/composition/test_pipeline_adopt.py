"""``neuralls pipeline adopt`` adopts generated stages from their files alone."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline.adopt import (
    Adoption,
    DatasetStage,
    FamilyAdopted,
    FamilyStage,
    NotGenerated,
    StageAdoption,
    TimingKept,
    TimingWritten,
    adopt_stages,
)
from neuralls.composition.pipeline.layout import UnitKind, family_out, unit_path
from neuralls.domain.pipeline.machine import MachineRoots, RootSpelling
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.family_members import MemberRole, member_path
from neuralls.platform.storage.generation_timing import (
    MANIFEST_WITHOUT_TIMING,
    GenerationTiming,
    InvalidManifestTimingError,
    UnrecordedGeneration,
    dataset_timing_location,
    read_dataset_timing,
    write_dataset_timing,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId

DATASET = "cg10-ani-64k"
STAGE = StageName(f"dataset-{DATASET}")
TIMING = RepoPath(dataset_timing_location(DatasetId(DATASET)))
DATASET_FILES = ("dataset.h5", "split.json")
OLD_TIMING_FIELDS = {"generation_duration_seconds": 12.5, "generation_peak_memory_bytes": 4096}

FAMILY = "tiny-ani"
FAMILY_STAGE = StageName(f"family-{FAMILY}")
FAMILY_UNIT = unit_path(UnitKind.FAMILY, FAMILY)
MEMBERS = ((MemberRole.CONSTRUCTION, 0), (MemberRole.CONSTRUCTION, 1), (MemberRole.HELD_OUT, 100))
FAMILY_TOML = f"""
[family]
kind = "rotated_anisotropy"
side = 5
eps = 1e-3
angle_deg = [20.0, 40.0]

[members]
construction_seeds = [0, 1]
held_out_seeds = [100]

[output]
dir = "${{NEURALLS_RAW_DIR}}/families/{FAMILY}"
"""


@pytest.fixture
def settings(neuralls_settings: NeurallsSettings, tmp_path: Path) -> NeurallsSettings:
    return neuralls_settings.model_copy(update={"raw_dir": tmp_path / "raw"})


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
def timing_file(checkout: CheckoutRoot) -> Path:
    return checkout.path.joinpath(*TIMING.path.parts)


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


@pytest.fixture
def family_stage(checkout: CheckoutRoot) -> FamilyStage:
    """The family's stage, its rendered unit written into the checkout."""
    unit = checkout.path.joinpath(*FAMILY_UNIT.path.parts)
    unit.parent.mkdir(parents=True)
    unit.write_text(FAMILY_TOML, encoding="utf-8")
    return FamilyStage(FAMILY_STAGE, (family_out(FAMILY),), FAMILY_UNIT)


@pytest.fixture
def family_dir(tmp_path: Path) -> Path:
    return tmp_path / "raw" / "families" / FAMILY


@pytest.mark.parametrize(
    ("manifest", "timing"),
    [
        pytest.param(OLD_TIMING_FIELDS, ResourceUsage(12.5, 4096), id="old-manifest-timing"),
        pytest.param({}, UnrecordedGeneration(MANIFEST_WITHOUT_TIMING), id="no-timing"),
    ],
)
def test_adopt_writes_the_manifest_timing_or_an_unrecorded_one(
    generated_dataset: Callable[[dict[str, object]], DatasetStage],
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
    timing_file: Path,
    manifest: dict[str, object],
    timing: GenerationTiming,
) -> None:
    stage = generated_dataset(manifest)

    adoption = adopt_stages((stage,), checkout, roots, settings)

    assert adoption == Adoption((TimingWritten(STAGE, TIMING, timing),))
    assert adoption.commit_targets() == (STAGE,)
    assert read_dataset_timing(timing_file) == timing


def test_a_kept_timing_is_left_as_it_is(
    generated_dataset: Callable[[dict[str, object]], DatasetStage],
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
    timing_file: Path,
) -> None:
    stage = generated_dataset(OLD_TIMING_FIELDS)
    kept = ResourceUsage(3.0, 7)
    write_dataset_timing(timing_file, kept)

    adoption = adopt_stages((stage,), checkout, roots, settings)

    assert adoption == Adoption((TimingKept(STAGE, TIMING),))
    assert read_dataset_timing(timing_file) == kept


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"generation_duration_seconds": 12.5}, id="duration-only"),
        pytest.param({"generation_peak_memory_bytes": 4096}, id="peak-only"),
    ],
)
def test_a_manifest_with_half_a_timing_is_refused(
    generated_dataset: Callable[[dict[str, object]], DatasetStage],
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
    manifest_path: Path,
    timing_file: Path,
    fields: dict[str, object],
) -> None:
    stage = generated_dataset(fields)

    with pytest.raises(InvalidManifestTimingError) as error:
        adopt_stages((stage,), checkout, roots, settings)

    assert error.value.path == manifest_path
    assert not timing_file.exists()


@pytest.mark.parametrize(
    ("written", "adopted"),
    [
        pytest.param(MEMBERS, lambda _: FamilyAdopted(FAMILY_STAGE), id="complete"),
        pytest.param(
            MEMBERS[:-1],
            lambda family_dir: NotGenerated(FAMILY_STAGE, (member_path(family_dir, *MEMBERS[-1]),)),
            id="member-missing",
        ),
    ],
)
def test_a_family_is_adopted_only_with_every_member(
    family_stage: FamilyStage,
    family_dir: Path,
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
    written: tuple[tuple[MemberRole, int], ...],
    adopted: Callable[[Path], StageAdoption],
) -> None:
    for role, seed in written:
        member = member_path(family_dir, role, seed)
        member.parent.mkdir(parents=True, exist_ok=True)
        member.write_bytes(b"")

    adoption = adopt_stages((family_stage,), checkout, roots, settings)

    assert adoption == Adoption((adopted(family_dir),))


def test_a_stage_with_a_missing_out_is_no_commit_target(
    generated_dataset: Callable[[dict[str, object]], DatasetStage],
    family_stage: FamilyStage,
    family_dir: Path,
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
) -> None:
    dataset = generated_dataset(OLD_TIMING_FIELDS)

    adoption = adopt_stages((family_stage, dataset), checkout, roots, settings)

    assert adoption.stages[0] == NotGenerated(FAMILY_STAGE, (family_dir,))
    assert adoption.commit_targets() == (STAGE,)
