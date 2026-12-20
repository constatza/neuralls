"""Offset-write round trips and completeness checks for dense ArrayStore backends."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest
import zarr

from neuralls.platform.storage.array_store import ArrayStore, Hdf5ArrayStore, ZarrArrayStore

MATRIX_NAME = "matrix"
VECTOR_NAME = "rhs"
FLOAT64 = "float64"
SEED = 7
TOTAL_ROWS = 6
FIRST_BATCH_ROWS = 2
N_ROWS = 3
N_COLUMNS = 4


@dataclass(frozen=True, slots=True)
class DenseRows:
    """Seeded dense rows split into two offset batches, shaped like a generated dataset."""

    matrices: np.ndarray
    vectors: np.ndarray


@dataclass(frozen=True, slots=True)
class Backend:
    """A store of one backend and how to read a named array back from its file."""

    store: ArrayStore
    read_back: Callable[[str], np.ndarray]


def _zarr_backend(root: Path) -> Backend:
    path = root / "store.zarr"
    return Backend(
        ZarrArrayStore(path),
        lambda name: np.asarray(zarr.open_group(str(path), mode="r")[name][:]),
    )


def _hdf5_backend(root: Path) -> Backend:
    path = root / "store.h5"

    def read_back(name: str) -> np.ndarray:
        with h5py.File(path, "r") as handle:
            return np.asarray(handle[name][:])

    return Backend(Hdf5ArrayStore(path), read_back)


@pytest.fixture
def rows() -> DenseRows:
    rng = np.random.default_rng(SEED)
    return DenseRows(
        matrices=rng.standard_normal((TOTAL_ROWS, N_ROWS, N_COLUMNS)),
        vectors=rng.standard_normal((TOTAL_ROWS, N_ROWS)),
    )


@pytest.fixture(params=[_zarr_backend, _hdf5_backend], ids=["zarr", "hdf5"])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Backend:
    open_backend: Callable[[Path], Backend] = request.param
    return open_backend(tmp_path)


def _write_in_two_batches(store: ArrayStore, name: str, data: np.ndarray) -> None:
    store.write_rows(name, 0, data[:FIRST_BATCH_ROWS])
    store.write_rows(name, FIRST_BATCH_ROWS, data[FIRST_BATCH_ROWS:])


def test_offset_roundtrip(backend: Backend, rows: DenseRows) -> None:
    store = backend.store
    store.create(MATRIX_NAME, (TOTAL_ROWS, *rows.matrices.shape[1:]), FLOAT64)
    store.create(VECTOR_NAME, (TOTAL_ROWS, *rows.vectors.shape[1:]), FLOAT64)
    _write_in_two_batches(store, MATRIX_NAME, rows.matrices)
    _write_in_two_batches(store, VECTOR_NAME, rows.vectors)
    store.close()

    np.testing.assert_array_equal(backend.read_back(MATRIX_NAME), rows.matrices)
    np.testing.assert_array_equal(backend.read_back(VECTOR_NAME), rows.vectors)


def test_short_source_raises_on_close(backend: Backend, rows: DenseRows) -> None:
    store = backend.store
    store.create(VECTOR_NAME, (TOTAL_ROWS, *rows.vectors.shape[1:]), FLOAT64)
    store.write_rows(VECTOR_NAME, 0, rows.vectors[: TOTAL_ROWS - 1])

    with pytest.raises(ValueError):
        store.close()


def test_write_beyond_shape_raises(backend: Backend, rows: DenseRows) -> None:
    store = backend.store
    store.create(VECTOR_NAME, (TOTAL_ROWS, *rows.vectors.shape[1:]), FLOAT64)
    with pytest.raises(ValueError):
        store.write_rows(VECTOR_NAME, TOTAL_ROWS - 1, rows.vectors[:2])
    store.write_rows(VECTOR_NAME, 0, rows.vectors)
    store.close()


def test_create_twice_raises(backend: Backend, rows: DenseRows) -> None:
    store = backend.store
    store.create(VECTOR_NAME, (TOTAL_ROWS, *rows.vectors.shape[1:]), FLOAT64)
    with pytest.raises(ValueError):
        store.create(VECTOR_NAME, (TOTAL_ROWS, *rows.vectors.shape[1:]), FLOAT64)
    store.write_rows(VECTOR_NAME, 0, rows.vectors)
    store.close()
