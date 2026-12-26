"""Shared helpers for tests that build real datasets and compare their contents."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import zarr
from scipy.sparse import csr_array

from neuralls.composition.generation.dataset_builder import build_dataset
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.platform.sparse_io.components import to_scipy
from neuralls.platform.sparse_io.protocol import SparseLocation
from neuralls.platform.sparse_io.registry import backend_for
from neuralls.platform.storage.dataset_readers import (
    DatasetArtifacts,
    ResolvedDatasetArtifact,
    resolve_dataset_artifacts,
)
from neuralls.platform.storage.manifest import (
    DatasetArtifact,
    DatasetManifest,
    DatasetScaling,
    DatasetStamp,
)
from neuralls.platform.storage.manifest_io import (
    read_dataset_manifest,
    save_dataset_manifest,
)
from neuralls.shared.digest import Digest, canonical_digest
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import MatrixFormat
from tests.digest_support import RowSliceable, array_digest

DEFAULT_TEST_PROBLEM = DatasetSourceProvenance(ScientificDescription("Test problem"))
"""The source problem stamped on datasets whose tests do not choose one."""

build_test_dataset = partial(build_dataset, source_provenance=DEFAULT_TEST_PROBLEM)
"""``build_dataset`` with the default problem; pass ``source_provenance=`` to override."""


def strip_provenance(dataset_dir: str | Path) -> None:
    """Rewrite a dataset's manifest without provenance, as a dataset generated earlier has none."""
    manifest = read_dataset_manifest(dataset_dir)
    save_dataset_manifest(dataset_dir, replace(manifest, stamp=None))


def write_stamped_manifest(
    dataset_dir: Path, presentation: DatasetPresentation, data: Digest
) -> None:
    """Write a manifest whose arrays have the digest ``data``, for a dataset without arrays."""
    artifact = DatasetArtifact(path="dataset.h5", format="hdf5", dtype="float64", shape=(1, 1))
    save_dataset_manifest(
        dataset_dir,
        DatasetManifest(
            matrix=artifact,
            rhs=artifact,
            solutions=artifact,
            scaling=DatasetScaling(NoScaling(), 1.0, "none", {}),
            stamp=DatasetStamp(presentation, data),
        ),
    )


@contextmanager
def open_resolved_array(artifact: ResolvedDatasetArtifact) -> Generator[RowSliceable]:
    """Open one dataset artifact lazily, without coercing dtype or loading it.

    The yielded memmap, zarr or h5py view supports axis-0 slicing and is only valid inside the
    ``with`` block (HDF5 closes its file).

    Raises:
        ValueError: If the format is unsupported or an HDF5 key is missing.
    """
    match artifact.format:
        case "zarr":
            yield zarr.open_array(str(artifact.path), mode="r")  # ty: ignore[invalid-yield]
        case "npy":
            yield np.load(artifact.path, mmap_mode="r")
        case "hdf5":
            if artifact.key is None:
                raise ValueError(f"HDF5 artifact at {artifact.path} is missing a required key")
            with h5py.File(str(artifact.path), "r") as f:
                yield f[artifact.key]
        case _:
            raise ValueError(
                f"Unsupported dataset artifact format {artifact.format!r} at {artifact.path}"
            )


def iter_csr_samples(artifact: ResolvedDatasetArtifact) -> Iterator[csr_array]:
    """Every CSR sample of a matrix artifact, in order, each read by its index.

    Raises:
        ValueError: If the artifact is not stored as CSR.
    """
    if artifact.matrix_format is not MatrixFormat.CSR:
        raise ValueError(f"Matrix artifact at {artifact.path} is not stored as CSR")
    reader, _ = backend_for(artifact.format)
    location = SparseLocation(path=artifact.path, key=artifact.key)
    count = reader.summary(location).sample_count
    return (to_scipy(reader.read_sample(location, index)) for index in range(count))


def _artifact_roles(artifacts: DatasetArtifacts) -> dict[str, ResolvedDatasetArtifact]:
    """Name every persisted artifact except the matrix by a stable, format-independent role."""
    roles: dict[str, ResolvedDatasetArtifact] = {
        "rhs": artifacts.rhs,
        "solutions": artifacts.solutions,
    }
    roles.update({f"params.{i}": param for i, param in enumerate(artifacts.params)})
    if artifacts.row_kind is not None:
        roles["row_kind"] = artifacts.row_kind
    if artifacts.matrix_sample_index is not None:
        roles["matrix_sample_index"] = artifacts.matrix_sample_index
    return roles


def _artifact_digest(artifact: ResolvedDatasetArtifact) -> Digest:
    with open_resolved_array(artifact) as array:
        return array_digest(array)


def _csr_sample_digest(matrix: csr_array) -> Digest:
    """Digest one CSR sample by its structure and values, never by its storage layout."""
    return canonical_digest(
        {
            "shape": list(matrix.shape),
            "indptr": array_digest(matrix.indptr),
            "indices": array_digest(matrix.indices),
            "data": array_digest(matrix.data),
        }
    )


def _matrix_digest(artifact: ResolvedDatasetArtifact) -> Digest:
    """Digest the matrix; a CSR container group is read and hashed sample by sample."""
    if artifact.matrix_format is not MatrixFormat.CSR:
        return _artifact_digest(artifact)
    return canonical_digest(
        {
            f"sample.{index}": _csr_sample_digest(sample)
            for index, sample in enumerate(iter_csr_samples(artifact))
        }
    )


def dataset_content_digest(data_dir: Path) -> Digest:
    """Digest a dataset's logical arrays, independent of storage format and location.

    Tests compare two datasets by it: equal arrays stored as hdf5, zarr or npy,
    or in different directories, give the same digest.
    """
    artifacts = resolve_dataset_artifacts(data_dir)
    digests = {
        role: _artifact_digest(artifact) for role, artifact in _artifact_roles(artifacts).items()
    }
    digests["matrix"] = _matrix_digest(artifacts.matrix)
    return canonical_digest(digests)
