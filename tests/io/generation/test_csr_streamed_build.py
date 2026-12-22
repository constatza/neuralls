"""The streamed CSR build stores the same content across formats, in the ragged layout.

The in-place overwrite it shares with dense builds is tested in
``test_dataset_overwrite.py``. The matrix source and streamed spec fixtures come
from ``tests/atomic_support.py`` through ``tests/io/generation/conftest.py``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.dataset_support import build_test_dataset, dataset_content_digest

from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.storage.dataset_readers import (
    load_matrix_sparse_sample,
)
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import DatasetFormat, MatrixFormat, SparsityPattern

_INTERRUPT_AFTER_BATCHES = 1
_RENAME = "rename"
_STAMP = "stamp"
_SINGLE_MATRIX_FILE = "A_000.txt"
_CONTENT_FORMATS: tuple[DatasetFormat, ...] = ("zarr", "hdf5")


@pytest.fixture
def csr_single_source(atomic_matrix_dir: Path) -> SourceSpec:
    return SourceSpec(matrix_path=str(atomic_matrix_dir / _SINGLE_MATRIX_FILE))


def _streamed_digests(source: SourceSpec, spec: DatasetSpec, root: Path) -> dict[str, str]:
    """Content digest of the same streamed CSR build, written once per storage format.

    Both formats go through ``write_csr_streamed``; only the container differs. The
    content digest hashes the stored arrays, so equal digests mean equal stored content.
    """
    digests: dict[str, str] = {}
    for dataset_format in _CONTENT_FORMATS:
        dataset_dir = root / dataset_format
        build_test_dataset(
            source,
            spec,
            str(dataset_dir),
            dataset_format=dataset_format,
            matrix_format=MatrixFormat.CSR,
            sparsity_pattern=SparsityPattern.RAGGED,
        )
        digests[dataset_format] = dataset_content_digest(dataset_dir)
    return digests


def test_csr_streamed_content_digest_matches_across_formats(
    atomic_source: SourceSpec, atomic_spec: DatasetSpec, tmp_path: Path
) -> None:
    """zarr and hdf5 hold the same streamed CSR content (ragged per sample), so the digests agree."""
    digests = _streamed_digests(atomic_source, atomic_spec, tmp_path)

    assert set(digests) == set(_CONTENT_FORMATS)
    assert len(set(digests.values())) == 1


def test_csr_streamed_round_trip_returns_the_source_matrix(
    dense_format: DatasetFormat,
    csr_single_source: SourceSpec,
    atomic_spec: DatasetSpec,
    atomic_matrix_dir: Path,
    tmp_path: Path,
) -> None:
    """Reading the stored sparse sample back gives the dense source matrix."""
    dataset_dir = tmp_path / "dataset"
    unnormalized = replace(atomic_spec, scaling=NoScaling())
    build_test_dataset(
        csr_single_source,
        unnormalized,
        str(dataset_dir),
        dataset_format=dense_format,
        matrix_format=MatrixFormat.CSR,
    )
    source_matrix = np.loadtxt(atomic_matrix_dir / _SINGLE_MATRIX_FILE)

    stored = load_matrix_sparse_sample(dataset_dir, 0).toarray()

    np.testing.assert_array_equal(stored, source_matrix)
