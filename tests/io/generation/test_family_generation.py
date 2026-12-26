"""Family member files: layout, matrix ids and round trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.composition.generation.family_generation import (
    StaleFamilyMembersError,
    generate_family,
)
from neuralls.domain.generation.families.members import build_member
from neuralls.domain.generation.file_sources import MatrixReaders
from neuralls.domain.generation.source_streams import open_matrix_stream
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.family import parse_family_config
from neuralls.platform.config.loaders.toml_file import load_raw_toml
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.archive_source import FsArchiveSource
from neuralls.platform.storage.matrix_readers import read_dense_npy, read_matrix

CONSTRUCTION_SEEDS = (0, 1, 2)
HELD_OUT_SEEDS = (100, 101)
FAMILY_NAME = "tiny-ani"

FAMILY_TOML = f"""
[family]
kind = "rotated_anisotropy"
side = 5
eps = 1e-3
angle_deg = [20.0, 40.0]

[members]
construction_seeds = {list(CONSTRUCTION_SEEDS)}
held_out_seeds = {list(HELD_OUT_SEEDS)}

[output]
dir = "${{NEURALLS_RAW_DIR}}/families/{FAMILY_NAME}"
"""


def _identical(a: csr_array, b: csr_array) -> bool:
    """Equal canonical CSR: same shape, row pointers, column indices and values."""
    return (
        a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


@pytest.fixture
def family_config(tmp_path: Path, neuralls_settings: NeurallsSettings) -> FamilyConfigFile:
    """A tiny anisotropy family whose output directory expands from the raw root."""
    path = tmp_path / "family.toml"
    path.write_text(FAMILY_TOML, encoding="utf-8")
    settings = neuralls_settings.model_copy(update={"raw_dir": tmp_path / "raw"})
    return parse_family_config(load_raw_toml(path), ConfigContext.for_file(path, settings))


def _ids(glob: str) -> tuple[int, ...]:
    stream = open_matrix_stream(
        glob,
        readers=MatrixReaders(generic=read_matrix, dense=read_dense_npy),
        archive_source=FsArchiveSource(),
    )
    return stream.sample_ids


def test_members_round_trip_with_seed_ids(family_config: FamilyConfigFile, tmp_path: Path) -> None:
    written = generate_family(family_config)

    root = tmp_path / "raw" / "families" / FAMILY_NAME
    assert family_config.output.dir == root
    assert set(written) == set(root.glob("*/*.npz"))
    assert _ids(f"{root}/construction/*.npz") == CONSTRUCTION_SEEDS
    assert _ids(f"{root}/held-out/*.npz") == HELD_OUT_SEEDS
    family = family_config.matrix_family()
    for seed in CONSTRUCTION_SEEDS:
        stored = read_matrix(root / "construction" / f"member-{seed:03d}.npz")
        assert _identical(stored, build_member(family, seed))


def test_a_shrunk_family_fails_listing_its_stale_members(
    family_config: FamilyConfigFile,
) -> None:
    generate_family(family_config)
    members = family_config.members.model_copy(
        update={"construction_seeds": CONSTRUCTION_SEEDS[:1], "held_out_seeds": HELD_OUT_SEEDS}
    )
    shrunk = family_config.model_copy(update={"members": members})
    root = family_config.output.dir
    before = {path: path.read_bytes() for path in root.rglob("*.npz")}

    with pytest.raises(StaleFamilyMembersError) as raised:
        generate_family(shrunk)

    assert raised.value.output_dir == root
    assert raised.value.stale == (
        Path("construction/member-001.npz"),
        Path("construction/member-002.npz"),
    )
    assert {path: path.read_bytes() for path in root.rglob("*.npz")} == before
