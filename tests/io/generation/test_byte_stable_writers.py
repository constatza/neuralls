"""Generating the same family member or dataset twice writes the same bytes, file by file.

The dataset source and spec fixtures come from ``tests/atomic_support.py`` through
``tests/io/generation/conftest.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.families import RotatedAnisotropy, UniformRange, build_member
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.storage.family_members import MemberRole, member_path, write_member
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.types import DatasetFormat, MatrixFormat

_MEMBER_SEED = 7
_DATASET_DIR = "dataset"

_VOLATILE_FILES = frozenset({DATASET_MANIFEST_FILENAME})
"""Files left out of the comparison: the manifest records the generation's wall time and peak memory."""

type Generation = Callable[[Path], None]
"""Writes one generation's files under the given root."""


def _member_generation(_source: SourceSpec, _spec: DatasetSpec) -> Generation:
    family = RotatedAnisotropy(side=5, eps=1e-3, angle_deg=UniformRange(20.0, 40.0))

    def _generate(root: Path) -> None:
        path = member_path(root, MemberRole.CONSTRUCTION, _MEMBER_SEED)
        write_member(path, build_member(family, _MEMBER_SEED))

    return _generate


def _dataset_generation(
    source: SourceSpec,
    spec: DatasetSpec,
    *,
    dataset_format: DatasetFormat,
    matrix_format: MatrixFormat,
) -> Generation:
    def _generate(root: Path) -> None:
        build_test_dataset(
            source,
            spec,
            str(root / _DATASET_DIR),
            dataset_format=dataset_format,
            matrix_format=matrix_format,
        )

    return _generate


@pytest.fixture(
    params=[
        _member_generation,
        partial(_dataset_generation, dataset_format="hdf5", matrix_format=MatrixFormat.DENSE),
        partial(_dataset_generation, dataset_format="zarr", matrix_format=MatrixFormat.DENSE),
        partial(_dataset_generation, dataset_format="hdf5", matrix_format=MatrixFormat.CSR),
        partial(_dataset_generation, dataset_format="zarr", matrix_format=MatrixFormat.CSR),
    ],
    ids=["family-member", "hdf5-dense", "zarr-dense", "hdf5-csr", "zarr-csr"],
)
def generation(
    request: pytest.FixtureRequest, atomic_source: SourceSpec, atomic_spec: DatasetSpec
) -> Generation:
    """One family member write, or one dataset build in a storage and matrix format."""
    return request.param(atomic_source, atomic_spec)


def _file_bytes(root: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name not in _VOLATILE_FILES
    }


def test_two_generations_are_byte_equal(generation: Generation, tmp_path: Path) -> None:
    generation(tmp_path / "first")
    generation(tmp_path / "second")

    first = _file_bytes(tmp_path / "first")
    assert first
    assert first == _file_bytes(tmp_path / "second")
