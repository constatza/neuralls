"""Tests for the hdf5 sparse reader over streamed groups."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.platform.sparse_io.components import CsrComponents, to_components
from neuralls.platform.sparse_io.hdf5_store import Hdf5SparseReader
from neuralls.platform.sparse_io.protocol import SparseLocation, SparseSummary
from neuralls.platform.sparse_io.registry import open_stream_writer
from neuralls.shared.types import LayoutType


def _assert_components_equal(actual: CsrComponents, expected: CsrComponents) -> None:
    assert actual.shape == expected.shape
    assert np.array_equal(actual.indptr, expected.indptr)
    assert np.array_equal(actual.indices, expected.indices)
    assert np.array_equal(actual.data, expected.data)


def _write(location: SparseLocation, matrices: Sequence[csr_array], layout: LayoutType) -> None:
    stream = open_stream_writer("hdf5", location, planned_samples=len(matrices), layout=layout)
    stream.write_batch(matrices)
    stream.close()


@pytest.mark.parametrize(
    ("matrices_fixture", "sample_count", "layout"),
    [
        ("per_sample_matrices", 3, LayoutType.MANY_MATRICES),
        ("shared_pattern_matrices", 4, LayoutType.SHARED_PATTERN),
    ],
    ids=["per_sample", "shared_pattern"],
)
def test_reader_round_trips_each_layout(
    request: pytest.FixtureRequest,
    hdf5_location: SparseLocation,
    matrices_fixture: str,
    sample_count: int,
    layout: LayoutType,
) -> None:
    matrices = request.getfixturevalue(matrices_fixture)
    _write(hdf5_location, matrices, layout)
    reader = Hdf5SparseReader()

    for index, matrix in enumerate(matrices):
        _assert_components_equal(reader.read_sample(hdf5_location, index), to_components(matrix))
    assert reader.summary(hdf5_location) == SparseSummary(sample_count=sample_count, layout=layout)


def test_reader_out_of_range_index_raises(
    hdf5_location: SparseLocation, per_sample_matrices: list[csr_array]
) -> None:
    _write(hdf5_location, per_sample_matrices, LayoutType.MANY_MATRICES)

    for bad_index in (-1, 3):
        with pytest.raises(IndexError):
            Hdf5SparseReader().read_sample(hdf5_location, bad_index)
