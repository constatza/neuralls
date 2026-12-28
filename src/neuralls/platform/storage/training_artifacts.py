"""Training artifact IO utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import zarr

from neuralls.platform.storage.dataset_readers import (
    read_training_sample_count,
    resolve_dataset_artifacts,
)
from neuralls.shared.types import MatrixFormat


@dataclass(frozen=True, slots=True)
class ZarrArraySource:
    """Array source referenced by a zarr path."""

    path: Path
    key: str | None = None

    def load_sample(self, sample_index: int) -> np.ndarray:
        arr = zarr.open_array(str(self.path), mode="r")
        data = arr[sample_index] if arr.ndim > 1 else arr[:]
        return np.asarray(data, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class NpyArraySource:
    """Array source referenced by a numpy path."""

    path: Path
    key: str | None = None

    def load_sample(self, sample_index: int) -> np.ndarray:
        array = np.load(self.path, mmap_mode="r")
        if array.ndim > 1:
            return np.asarray(array[sample_index], dtype=np.float64)
        return np.asarray(array, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Hdf5ArraySource:
    """Array source backed by a named dataset inside an HDF5 file."""

    path: Path
    key: str

    def load_sample(self, sample_index: int) -> np.ndarray:
        with h5py.File(str(self.path), "r") as f:
            ds = f[self.key]
            data = ds[sample_index] if ds.ndim > 1 else ds[:]  # type: ignore[index]
            return np.asarray(data, dtype=np.float64)


type ArraySource = NpyArraySource | ZarrArraySource | Hdf5ArraySource


@dataclass(frozen=True, slots=True)
class TrainingArrays:
    """Resolved training dataset artifact sources and metadata."""

    rhs_source: ArraySource
    solutions_source: ArraySource
    matrix_source: ArraySource
    sample_count: int
    parameter_sources: tuple[ArraySource, ...] = ()
    matrix_format: MatrixFormat | None = None
    """``None`` means the matrix is a flat dense array; ``CSR`` means ``matrix_source``
    addresses an HDF5/zarr group of CSR components, not a leaf array DLKit's generic
    path-based entries can open."""


def _source_from_artifact(path: Path, format_name: str, *, key: str | None = None) -> ArraySource:
    if format_name == "zarr":
        return ZarrArraySource(path=path)
    if format_name == "npy":
        return NpyArraySource(path=path)
    if format_name == "hdf5":
        if key is None:
            raise ValueError(f"HDF5 artifact at {path} is missing a required key")
        return Hdf5ArraySource(path=path, key=key)
    raise ValueError(f"Unsupported training array format {format_name!r} at {path}")


def load_training_arrays(data_dir: Path) -> TrainingArrays:
    """Resolve training dataset artifact sources from a manifest-driven directory."""
    artifacts = resolve_dataset_artifacts(data_dir)
    sample_count = read_training_sample_count(artifacts)
    return TrainingArrays(
        rhs_source=_source_from_artifact(
            artifacts.rhs.path, artifacts.rhs.format, key=artifacts.rhs.key
        ),
        solutions_source=_source_from_artifact(
            artifacts.solutions.path,
            artifacts.solutions.format,
            key=artifacts.solutions.key,
        ),
        matrix_source=_source_from_artifact(
            artifacts.matrix.path, artifacts.matrix.format, key=artifacts.matrix.key
        ),
        sample_count=sample_count,
        parameter_sources=tuple(
            _source_from_artifact(a.path, a.format, key=a.key) for a in artifacts.params
        ),
        matrix_format=artifacts.matrix.matrix_format,
    )


def load_array_source_sample(source: ArraySource, sample_index: int) -> np.ndarray:
    """Load one sample from a tagged array source."""
    return source.load_sample(sample_index)
