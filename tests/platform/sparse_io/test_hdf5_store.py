"""Tests for the hdf5 sparse writer and reader."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.platform.sparse_io.components import CsrComponents, to_components
from neuralls.platform.sparse_io.hdf5_store import (
    HDF5_GROUP_KEY,
    Hdf5SparseReader,
    Hdf5SparseWriter,
)
from neuralls.platform.sparse_io.layout import (
    DATA_ARRAY,
    INDICES_ARRAY,
    INDPTR_ARRAY,
    SAMPLE_OFFSETS_ARRAY,
    SHAPE_ARRAY,
    pack_per_sample,
    pack_shared_pattern,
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


def _assert_member(group: h5py.Group, name: str, expected: np.ndarray) -> None:
    dataset = group[name]
    assert isinstance(dataset, h5py.Dataset)
    assert dataset.dtype == expected.dtype
    assert dataset.shape == expected.shape
    assert np.array_equal(dataset[()], expected)


# --- Step 3: writer -------------------------------------------------------


def _per_sample_members(matrices: Sequence[csr_array]) -> dict[str, np.ndarray]:
    packed = pack_per_sample(matrices)
    return {
        INDPTR_ARRAY: packed.indptr,
        INDICES_ARRAY: packed.indices,
        DATA_ARRAY: packed.data,
        SAMPLE_OFFSETS_ARRAY: packed.sample_offsets,
        SHAPE_ARRAY: packed.shape,
    }


def _shared_pattern_members(matrices: Sequence[csr_array]) -> dict[str, np.ndarray]:
    packed = pack_shared_pattern(matrices)
    return {
        INDPTR_ARRAY: packed.indptr,
        INDICES_ARRAY: packed.indices,
        DATA_ARRAY: packed.data,
        SHAPE_ARRAY: packed.shape,
    }


@pytest.mark.parametrize(
    ("matrices", "members"),
    [
        ("per_sample_matrices", _per_sample_members),
        ("shared_pattern_matrices", _shared_pattern_members),
    ],
    ids=["per-sample", "shared-pattern"],
)
def test_writer_stores_exactly_the_members_of_its_layouts_pack(
    request: pytest.FixtureRequest,
    hdf5_location: SparseLocation,
    matrices: str,
    members: Callable[[Sequence[csr_array]], dict[str, np.ndarray]],
) -> None:
    samples: list[csr_array] = request.getfixturevalue(matrices)
    Hdf5SparseWriter().write(hdf5_location, _components(samples))
    expected = members(samples)

    with h5py.File(hdf5_location.path, "r") as file:
        group = file[HDF5_GROUP_KEY]
        assert isinstance(group, h5py.Group)
        assert set(group) == set(expected)
        for name, array in expected.items():
            _assert_member(group, name, array)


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


def test_writer_overwrites_existing_group(
    hdf5_location: SparseLocation,
    per_sample_matrices: list[csr_array],
    shared_pattern_matrices: list[csr_array],
) -> None:
    writer = Hdf5SparseWriter()
    writer.write(hdf5_location, _components(per_sample_matrices))
    writer.write(hdf5_location, _components(shared_pattern_matrices))

    with h5py.File(hdf5_location.path, "r") as file:
        group = file[HDF5_GROUP_KEY]
        assert isinstance(group, h5py.Group)
        assert SAMPLE_OFFSETS_ARRAY not in group
        assert group[SHAPE_ARRAY].shape == (4, 2)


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


@pytest.mark.parametrize("bad_index", [-1, 3])
def test_reader_out_of_range_index_raises(
    hdf5_location: SparseLocation, per_sample_matrices: list[csr_array], bad_index: int
) -> None:
    Hdf5SparseWriter().write(hdf5_location, _components(per_sample_matrices))

    with pytest.raises(IndexError):
        Hdf5SparseReader().read_sample(hdf5_location, bad_index)
