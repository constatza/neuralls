"""Member names and pure packing for CSR samples stored as flat arrays.

The on-disk schema, member by member, is documented in this package's ``README.md``.
This module names the members and builds the flat arrays; it performs no I/O.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array

from neuralls.platform.sparse_io.components import (
    INDEX_DTYPE,
    VALUE_DTYPE,
    to_components,
)

INDPTR_ARRAY: Final = "indptr"
INDICES_ARRAY: Final = "indices"
DATA_ARRAY: Final = "data"
SAMPLE_OFFSETS_ARRAY: Final = "sample_offsets"
SHAPE_ARRAY: Final = "shape"
"""Member name of the (N, 2) int64 per-sample shape array."""

SHAPE_COLUMNS: Final = 2
"""A matrix shape is (rows, cols)."""


@dataclass(frozen=True, slots=True)
class PerSamplePack:
    """Flat per-sample arrays for ``LayoutType.MANY_MATRICES``."""

    indptr: NDArray[np.int64]
    indices: NDArray[np.int64]
    data: NDArray[np.float64]
    sample_offsets: NDArray[np.int64]
    shape: NDArray[np.int64]


def convert_once[T](matrices: Sequence[csr_array], convert: Callable[[csr_array], T]) -> list[T]:
    """``[convert(m) for m in matrices]``, converting each distinct matrix object once.

    A batch repeats its binding's one matrix object on every row, and the conversion (a copy
    and an index sort) is deterministic, so reusing it per object changes no stored byte.
    """
    converted: dict[int, T] = {}
    for matrix in matrices:
        if id(matrix) not in converted:
            converted[id(matrix)] = convert(matrix)
    return [converted[id(matrix)] for matrix in matrices]


def shape_table(shapes: Sequence[tuple[int, int]]) -> NDArray[np.int64]:
    """Return the (N, 2) int64 shape array for a list of matrix shapes."""
    return np.asarray(shapes, dtype=INDEX_DTYPE).reshape(len(shapes), SHAPE_COLUMNS)


def indptr_offsets(shape_array: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the (N + 1) offsets of each sample's indptr inside the flat indptr array.

    Sample i owns ``rows_i + 1`` indptr entries, so the offsets are the
    cumulative sums of ``rows + 1``.
    """
    row_counts = shape_array[:, 0] + 1
    return np.concatenate(([0], np.cumsum(row_counts))).astype(INDEX_DTYPE)


def pack_per_sample(matrices: Sequence[csr_array]) -> PerSamplePack:
    """Concatenate per-sample CSR arrays into the ``MANY_MATRICES`` layout.

    Args:
        matrices: One or more CSR samples, each with its own pattern.

    Returns:
        The flat arrays and offsets described in the storage module docstring.
    """
    parts = convert_once(matrices, to_components)
    shape_array = shape_table([part.shape for part in parts])
    nnz_counts = np.array([part.data.shape[0] for part in parts], dtype=INDEX_DTYPE)
    return PerSamplePack(
        indptr=np.concatenate([part.indptr for part in parts]).astype(INDEX_DTYPE, copy=False),
        indices=np.concatenate([part.indices for part in parts]).astype(INDEX_DTYPE, copy=False),
        data=np.concatenate([part.data for part in parts]).astype(VALUE_DTYPE, copy=False),
        sample_offsets=np.concatenate(([0], np.cumsum(nnz_counts))).astype(INDEX_DTYPE),
        shape=shape_array,
    )
