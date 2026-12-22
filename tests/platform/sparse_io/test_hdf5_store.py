"""Tests for the hdf5 sparse writer and reader."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.platform.sparse_io.components import CsrComponents, to_components
from neuralls.platform.sparse_io.hdf5_store import (
    Hdf5SparseReader,
    Hdf5SparseWriter,
)
from neuralls.platform.sparse_io.protocol import SparseLocation, SparseSummary
from neuralls.shared.types import LayoutType


def _assert_components_equal(actual: CsrComponents, expected: CsrComponents) -> None:
    assert actual.shape == expected.shape
    assert np.array_equal(actual.indptr, expected.indptr)
    assert np.array_equal(actual.indices, expected.indices)
    assert np.array_equal(actual.data, expected.data)


def _components(matrices: Sequence[csr_array]) -> list[CsrComponents]:
    return [to_components(matrix) for matrix in matrices]


def test_writer_returns_summary_with_layout(
    hdf5_location: SparseLocation,
    per_sample_matrices: list[csr_array],
    shared_pattern_matrices: list[csr_array],
) -> None:
    writer = Hdf5SparseWriter()

    per_sample = writer.write(hdf5_location, _components(per_sample_matrices))
    shared = writer.write(hdf5_location, _components(shared_pattern_matrices))

    assert (per_sample.sample_count, per_sample.layout) == (3, LayoutType.MANY_MATRICES)
    assert (shared.sample_count, shared.layout) == (4, LayoutType.SHARED_PATTERN)


def test_writer_rejects_empty_sample_list(hdf5_location: SparseLocation) -> None:
    with pytest.raises(ValueError):
        Hdf5SparseWriter().write(hdf5_location, [])


# --- Step 4: reader -------------------------------------------------------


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
    samples = _components(request.getfixturevalue(matrices_fixture))
    Hdf5SparseWriter().write(hdf5_location, samples)
    reader = Hdf5SparseReader()

    for index, expected in enumerate(samples):
        _assert_components_equal(reader.read_sample(hdf5_location, index), expected)
    assert reader.summary(hdf5_location) == SparseSummary(sample_count=sample_count, layout=layout)


def test_reader_out_of_range_index_raises(
    hdf5_location: SparseLocation, per_sample_matrices: list[csr_array]
) -> None:
    Hdf5SparseWriter().write(hdf5_location, _components(per_sample_matrices))

    for bad_index in (-1, 3):
        with pytest.raises(IndexError):
            Hdf5SparseReader().read_sample(hdf5_location, bad_index)
