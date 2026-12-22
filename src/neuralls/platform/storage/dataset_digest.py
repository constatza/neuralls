"""Content digest of a generated dataset directory.

`dataset_content_digest` hashes the *logical* arrays, independent of storage
format and location.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

from scipy.sparse import csr_array

from neuralls.platform.storage.dataset_readers import (
    DatasetArtifacts,
    ResolvedDatasetArtifact,
    iter_csr_samples,
    open_resolved_array,
    resolve_dataset_artifacts,
)
from neuralls.shared.digest import Digest, array_digest, canonical_digest
from neuralls.shared.types import MatrixFormat

_HASH_THREADS: Final = 4
"""Threads hashing CSR samples; reads stay serial, so a few threads keep up with them."""

_HASH_IN_FLIGHT: Final = 2 * _HASH_THREADS
"""Samples read ahead of the hashing threads, bounding the samples held in memory."""


def _artifact_roles(artifacts: DatasetArtifacts) -> dict[str, ResolvedDatasetArtifact]:
    """Name every persisted artifact by a stable, format-independent role."""
    roles: dict[str, ResolvedDatasetArtifact] = {
        "matrix": artifacts.matrix,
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


def _matrix_digest(data_dir: Path, artifact: ResolvedDatasetArtifact) -> Digest:
    """Digest the matrix role; a CSR dataset is hashed sample by sample as CSR.

    A CSR matrix artifact is a container group (zarr or hdf5), not one flat array, so it
    cannot be streamed through `open_resolved_array`. The samples are read in order through
    one opened container and hashed by their CSR components on a few threads: sha256
    releases the GIL, so hashing overlaps the next reads. At most `_HASH_IN_FLIGHT` samples
    are held at once, and the digests are combined in sample order, so the result equals
    hashing the samples one by one.
    """
    if artifact.matrix_format is not MatrixFormat.CSR:
        return _artifact_digest(artifact)
    with ThreadPoolExecutor(max_workers=_HASH_THREADS) as pool:
        sample_digests = pool.map(
            _csr_sample_digest, iter_csr_samples(artifact), buffersize=_HASH_IN_FLIGHT
        )
        digests = {f"sample.{index}": digest for index, digest in enumerate(sample_digests)}
    if len(digests) != artifact.shape[0]:
        raise ValueError(
            f"CSR matrix artifact at {data_dir} holds {len(digests)} samples, "
            f"its manifest records {artifact.shape[0]}"
        )
    return canonical_digest(digests)


def dataset_content_digest(data_dir: Path) -> Digest:
    """Recompute the logical-content digest of a dataset from scratch.

    Every manifest artifact is opened lazily through the dataset readers and
    streamed through `array_digest`, so the result is identical for the same
    arrays stored as hdf5, zarr or npy, and does not depend on `data_dir`.

    Args:
        data_dir (Path): Dataset directory holding the manifest.

    Returns:
        Digest: ``sha256:<hex>`` over ``{role: array digest}``.

    Raises:
        FileNotFoundError: If the manifest or an artifact is missing.
    """
    artifacts = resolve_dataset_artifacts(data_dir)
    roles = _artifact_roles(artifacts)
    digests = {
        role: _artifact_digest(artifact) for role, artifact in roles.items() if role != "matrix"
    }
    digests["matrix"] = _matrix_digest(data_dir, artifacts.matrix)
    return canonical_digest(digests)
