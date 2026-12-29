"""`matrix_digest`: one matrix has one digest in every layout, and another matrix another."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import coo_array, csr_array

from neuralls.domain.matrix_identity import (
    MalformedMatrixDigestError,
    MatrixDigest,
    matrix_digest,
)
from neuralls.shared.types import SystemMatrix


@pytest.fixture
def dense() -> np.ndarray:
    return np.array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])


def _unsorted_indices(dense: np.ndarray) -> csr_array:
    matrix = csr_array(dense)
    reversed_rows = [
        slice(matrix.indptr[row], matrix.indptr[row + 1]) for row in range(dense.shape[0])
    ]
    indices, data = matrix.indices.copy(), matrix.data.copy()
    for row in reversed_rows:
        indices[row], data[row] = matrix.indices[row][::-1], matrix.data[row][::-1]
    return csr_array((data, indices, matrix.indptr), shape=dense.shape)


def _stored_zeros(dense: np.ndarray) -> csr_array:
    rows, columns = np.indices(dense.shape)
    return csr_array((dense.ravel(), (rows.ravel(), columns.ravel())), shape=dense.shape)


def _split_entries(dense: np.ndarray) -> csr_array:
    """Every entry stored as two halves, which CSR sums."""
    rows, columns = np.nonzero(dense)
    halves = dense[rows, columns] / 2
    return csr_array(
        coo_array((np.tile(halves, 2), (np.tile(rows, 2), np.tile(columns, 2))), shape=dense.shape)
    )


@pytest.mark.parametrize(
    "layout",
    [
        csr_array,
        _unsorted_indices,
        _stored_zeros,
        _split_entries,
        lambda dense: dense.astype(np.float32),
        lambda dense: np.asfortranarray(dense),
        lambda dense: csr_array(dense).astype(np.float32),
    ],
    ids=["csr", "unsorted", "stored-zeros", "split-entries", "float32", "fortran", "csr-float32"],
)
def test_every_layout_of_one_matrix_has_its_dense_digest(dense: np.ndarray, layout) -> None:
    other: SystemMatrix = layout(dense)

    assert matrix_digest(other) == matrix_digest(dense)


@pytest.fixture
def distinct(dense: np.ndarray) -> tuple[np.ndarray, ...]:
    """Matrices differing in a value or in shape; the last is the float32 copy of the one before."""
    tenths = np.array([[0.1, -0.2], [-0.2, 0.3]])
    return (
        dense,
        dense + np.diag([1.0, 0.0, 0.0]),
        np.zeros((3, 3)),
        np.zeros((4, 4)),
        tenths,
        tenths.astype(np.float32),
    )


def test_another_value_or_shape_is_another_digest(distinct: tuple[np.ndarray, ...]) -> None:
    """A float32 copy that rounds a value is another matrix."""
    assert len({matrix_digest(matrix) for matrix in distinct}) == len(distinct)


def test_a_digest_is_64_lowercase_hex_digits() -> None:
    with pytest.raises(MalformedMatrixDigestError) as raised:
        MatrixDigest("ABC")

    assert raised.value.text == "ABC"
