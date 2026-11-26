"""`[output].matrix_replication`: one stored CSR matrix per matrix id, or one per row.

The per-row layout is the oracle: every reader must hand each row the same matrix from
either layout, so a dataset regenerated under the new default is read exactly like the
old one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array
from tests.dataset_support import build_test_dataset

from neuralls.composition.comparison.source_handlers import require_dataset_row
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.storage.comparison import load_comparison_matrix
from neuralls.platform.storage.dataset_digest import dataset_content_digest
from neuralls.platform.storage.dataset_readers import (
    load_dense_training_arrays,
    load_matrix_sample_index,
    load_row_matrix,
    try_read_matrix_scaling,
)
from neuralls.platform.storage.fit_data import FsFitDataLoader
from neuralls.platform.storage.manifest_io import read_dataset_manifest
from neuralls.shared.types import DatasetFormat, MatrixFormat, MatrixReplication


def _build(
    source: SourceSpec,
    spec: DatasetSpec,
    dataset_dir: Path,
    dataset_format: DatasetFormat,
    replication: MatrixReplication,
) -> Path:
    build_test_dataset(
        source,
        spec,
        str(dataset_dir),
        dataset_format=dataset_format,
        matrix_format=MatrixFormat.CSR,
        matrix_replication=replication,
    )
    return dataset_dir


@pytest.fixture
def per_row_dataset(
    atomic_source: SourceSpec, atomic_spec: DatasetSpec, dense_format: DatasetFormat, tmp_path: Path
) -> Path:
    return _build(
        atomic_source,
        atomic_spec,
        tmp_path / "per-row",
        dense_format,
        MatrixReplication.DUPLICATE_PER_SAMPLE,
    )


@pytest.fixture
def per_binding_dataset(
    atomic_source: SourceSpec, atomic_spec: DatasetSpec, dense_format: DatasetFormat, tmp_path: Path
) -> Path:
    return _build(
        atomic_source,
        atomic_spec,
        tmp_path / "per-id",
        dense_format,
        MatrixReplication.ONE_PER_BINDING,
    )


@pytest.fixture
def default_dataset(
    atomic_source: SourceSpec, atomic_spec: DatasetSpec, dense_format: DatasetFormat, tmp_path: Path
) -> Path:
    build_test_dataset(
        atomic_source,
        atomic_spec,
        str(tmp_path / "default"),
        dataset_format=dense_format,
        matrix_format=MatrixFormat.CSR,
    )
    return tmp_path / "default"


def _same_csr(left: csr_array, right: csr_array) -> bool:
    return (
        left.shape == right.shape
        and np.array_equal(left.indptr, right.indptr)
        and np.array_equal(left.indices, right.indices)
        and np.array_equal(left.data, right.data)
    )


def test_one_per_binding_stores_each_matrix_id_once(per_binding_dataset: Path) -> None:
    manifest = read_dataset_manifest(per_binding_dataset)
    distinct_ids = np.unique(load_matrix_sample_index(per_binding_dataset)).size

    assert distinct_ids < manifest.rhs.shape[0]
    assert manifest.matrix.shape == (distinct_ids,)
    assert manifest.matrix.n_matrix_samples == distinct_ids


def test_one_per_binding_is_the_default(default_dataset: Path, per_binding_dataset: Path) -> None:
    assert dataset_content_digest(default_dataset) == dataset_content_digest(per_binding_dataset)


def test_every_row_reads_the_matrix_and_vectors_of_the_per_row_layout(
    per_row_dataset: Path, per_binding_dataset: Path
) -> None:
    rows = read_dataset_manifest(per_row_dataset).rhs.shape[0]

    assert np.array_equal(
        load_matrix_sample_index(per_row_dataset), load_matrix_sample_index(per_binding_dataset)
    )
    for old, new in zip(
        load_dense_training_arrays(per_row_dataset),
        load_dense_training_arrays(per_binding_dataset),
        strict=True,
    ):
        assert np.array_equal(old, new)
    assert all(
        _same_csr(load_row_matrix(per_row_dataset, row), load_row_matrix(per_binding_dataset, row))
        for row in range(rows)
    )


def test_comparison_and_fit_readers_address_matrices_by_dataset_row(
    per_row_dataset: Path, per_binding_dataset: Path
) -> None:
    rows = read_dataset_manifest(per_row_dataset).rhs.shape[0]
    bindings = load_matrix_sample_index(per_row_dataset)
    loader = FsFitDataLoader()

    for row in range(rows):
        assert require_dataset_row(per_binding_dataset, row) == row
        assert _same_csr(
            load_comparison_matrix(per_row_dataset, row),
            load_comparison_matrix(per_binding_dataset, row),
        )
        assert _same_csr(
            loader.scaled_matrix(per_row_dataset, row, int(bindings[row])),
            loader.scaled_matrix(per_binding_dataset, row, int(bindings[row])),
        )
        assert try_read_matrix_scaling(per_row_dataset, row) == try_read_matrix_scaling(
            per_binding_dataset, row
        )


def test_a_row_outside_the_dataset_is_refused(per_binding_dataset: Path) -> None:
    rows = read_dataset_manifest(per_binding_dataset).rhs.shape[0]

    with pytest.raises(ValueError):
        require_dataset_row(per_binding_dataset, rows)


def test_per_binding_digest_differs_from_per_row_when_rows_share_a_matrix(
    per_row_dataset: Path, per_binding_dataset: Path
) -> None:
    assert dataset_content_digest(per_row_dataset) != dataset_content_digest(per_binding_dataset)


def test_single_matrix_datasets_are_stored_and_hashed_alike_in_both_modes(
    atomic_matrix_dir: Path, atomic_spec: DatasetSpec, dense_format: DatasetFormat, tmp_path: Path
) -> None:
    """One matrix was always stored once, so its datasets keep their content digest."""
    single = SourceSpec(matrix_path=str(atomic_matrix_dir / "A_000.txt"))
    digests = {
        dataset_content_digest(
            _build(single, atomic_spec, tmp_path / replication.value, dense_format, replication)
        )
        for replication in MatrixReplication
    }

    assert len(digests) == 1
