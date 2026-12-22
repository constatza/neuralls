"""Model types the digest canonicalizer is exercised on, and the logical array digest tests compare
stored datasets by."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Protocol

import numpy as np
from pydantic import BaseModel

from neuralls.shared.digest import Cosmetic, Digest, InputConfig, InputData


class CosmeticModel(BaseModel):
    """Pydantic model with one identity field and one cosmetic label."""

    value: int = 1
    label: Annotated[str, Cosmetic()] = "a"


class DefaultModel(BaseModel):
    """Pydantic model whose default value feeds identity."""

    threshold: float = 0.0


@dataclass(frozen=True)
class CosmeticDataclass:
    """Dataclass with one identity field and one cosmetic label."""

    value: int = 1
    label: Annotated[str, Cosmetic()] = "a"


class InputModel(BaseModel):
    """Pydantic model with data and config file inputs."""

    data: Annotated[Path | None, InputData()] = None
    config: Annotated[Path | None, InputConfig()] = None


class UnmarkedPathModel(BaseModel):
    """Pydantic model with an unmarked Path (must fail at digest time)."""

    path: Path


class Unknown:
    """A type the canonicalizer does not know."""


ARRAY_CHUNK_BYTES = 64 * 1024 * 1024
"""Bytes of one axis-0 chunk `array_digest` streams; a test shrinks it to check chunking."""


class RowSliceable(Protocol):
    """Array-like readable in axis-0 slices (numpy, memmap, h5py, zarr)."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Array shape (read-only, as numpy exposes it)."""
        ...

    @property
    def dtype(self) -> Any:
        """Element dtype (read-only, as numpy exposes it)."""
        ...

    def __getitem__(self, key: Any) -> Any:
        """Return the sub-array selected by ``key`` (a row slice, or ``()`` for 0-d)."""
        ...


def array_digest(array: RowSliceable | np.ndarray) -> Digest:
    """Digest an array's *logical* content: dtype, shape and values.

    Independent of the storage format (npy/HDF5/zarr) and of library-version file layout, so
    tests compare datasets stored in different formats by it. Values stream through in axis-0
    chunks, so an on-disk array is never fully materialized; byte order is normalized to
    little-endian.
    """
    dtype = np.dtype(array.dtype).newbyteorder("<")
    shape = tuple(int(n) for n in array.shape)
    hasher = hashlib.sha256(f"{dtype.str}|{shape}".encode("ascii"))
    if not shape:
        hasher.update(np.asarray(array[()], dtype=dtype).tobytes())
        return Digest(f"sha256:{hasher.hexdigest()}")
    row_bytes = max(1, dtype.itemsize * math.prod(shape[1:]))
    rows_per_chunk = max(1, ARRAY_CHUNK_BYTES // row_bytes)
    for start in range(0, shape[0], rows_per_chunk):
        chunk = np.asarray(array[start : start + rows_per_chunk], dtype=dtype)
        hasher.update(np.ascontiguousarray(chunk).tobytes())
    return Digest(f"sha256:{hasher.hexdigest()}")
