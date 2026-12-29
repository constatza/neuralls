"""Shared helpers for tests that build real datasets and compare their contents."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import zarr
from dlkit.infrastructure.io.index import save_split_indices
from dlkit.infrastructure.types.split import IndexSplit
from scipy.sparse import csr_array

from neuralls.composition.generation.dataset_builder import (
    GeneratedDataset,
    build_dataset,
    start_build,
)
from neuralls.composition.generation.dataset_plan import plan_dataset
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.split_records import pinned_split_record
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.domain.solver.models.matrix_members import matrix_members
from neuralls.platform.config.models.data_models import DataConfigFile, SplitConfig
from neuralls.platform.sparse_io.components import to_scipy
from neuralls.platform.sparse_io.protocol import SparseLocation
from neuralls.platform.sparse_io.registry import reader_for
from neuralls.platform.storage.dataset_readers import (
    DatasetArtifacts,
    ResolvedDatasetArtifact,
    load_matrix_sample_index,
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
from neuralls.platform.storage.matrix_members import (
    decode_matrix_members,
    matrix_members_path,
    write_matrix_members,
)
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import Digest, canonical_digest
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import (
    DatasetFormat,
    MatrixFormat,
    MatrixReplication,
    MatrixSampleId,
    SparsityPattern,
)
from tests.digest_support import RowSliceable, array_digest

DEFAULT_TEST_PROBLEM = DatasetSourceProvenance(ScientificDescription("Test problem"))
"""The source problem stamped on datasets whose tests do not choose one."""


def build_test_dataset(
    source: SourceSpec,
    spec: DatasetSpec,
    dataset_dir: str,
    *,
    source_provenance: DatasetSourceProvenance = DEFAULT_TEST_PROBLEM,
    dataset_format: DatasetFormat = "hdf5",
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    sparsity_pattern: SparsityPattern = SparsityPattern.RAGGED,
    matrix_replication: MatrixReplication = MatrixReplication.ONE_PER_BINDING,
) -> GeneratedDataset:
    """Start a build at ``dataset_dir`` and run it, with the default problem and split."""
    with start_build(Path(dataset_dir), dataset_format) as build:
        return build_dataset(
            source,
            spec,
            build,
            source_provenance=source_provenance,
            split=SplitConfig(),
            matrix_format=matrix_format,
            sparsity_pattern=sparsity_pattern,
            matrix_replication=matrix_replication,
        )


def generate_config(config: DataConfigFile, data_dir: Path) -> Path:
    """Generate the dataset ``config`` names under ``data_dir``; return its directory."""
    planned = plan_dataset(config)
    with start_build(data_dir / config.id, config.output.dataset_format) as build:
        return build_dataset(
            planned.source,
            planned.spec,
            build,
            source_provenance=planned.source_provenance,
            split=planned.split,
        ).directory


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
    reader = reader_for(artifact.format)
    location = SparseLocation(path=artifact.path, key=artifact.key)
    count = reader.summary(location).sample_count
    return (to_scipy(reader.read_sample(location, index)) for index in range(count))


def stored_csr_sample(dataset_dir: Path, sample_index: int) -> csr_array:
    """One stored CSR matrix sample of a dataset, by storage position."""
    artifact = resolve_dataset_artifacts(dataset_dir).matrix
    reader = reader_for(artifact.format)
    location = SparseLocation(path=artifact.path, key=artifact.key)
    return to_scipy(reader.read_sample(location, sample_index))


def stored_dense_sample(dataset_dir: Path, sample_index: int = 0) -> np.ndarray:
    """One stored matrix sample of a dataset as a dense array, by storage position."""
    artifact = resolve_dataset_artifacts(dataset_dir).matrix
    if artifact.matrix_format is MatrixFormat.CSR:
        return stored_csr_sample(dataset_dir, sample_index).toarray()
    with open_resolved_array(artifact) as array:
        return np.asarray(array[sample_index : sample_index + 1], dtype=np.float64)[0]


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


def repin_split(dataset_dir: Path, split: IndexSplit) -> None:
    """Pin ``split`` for a built dataset with the members of its sides, as a build would."""
    path = matrix_members_path(dataset_dir)
    built = decode_matrix_members(path.read_text(encoding="utf-8"), path)
    digests = {
        MatrixSampleId(matrix_id): digest
        for side in (built.fit, built.held_out)
        for matrix_id, digest in side.items()
    }
    save_split_indices(split, dataset_dir / SPLIT_FILENAME)
    record = pinned_split_record(
        dataset_dir, split, load_matrix_sample_index(dataset_dir), FS_SPLIT_STORE
    )
    write_matrix_members(dataset_dir, matrix_members(record, digests))
