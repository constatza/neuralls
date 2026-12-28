"""Write-side storage for CSR system matrices.

The on-disk schema is documented in ``platform/sparse_io/README.md``. Writing goes through the sparse
backend registry, so a dataset holds either a zarr group or an hdf5 group.
"""

from __future__ import annotations

from pathlib import Path

from neuralls.platform.sparse_io.protocol import (
    SparseLocation,
    SparseReader,
    SparseStreamWriter,
)
from neuralls.platform.sparse_io.registry import open_stream_writer, reader_for
from neuralls.platform.storage.manifest import DatasetArtifact
from neuralls.shared.types import DatasetFormat, LayoutType, MatrixFormat

_ZARR_FORMAT: DatasetFormat = "zarr"
_CSR_STREAM_FORMATS: frozenset[DatasetFormat] = frozenset({"zarr", "hdf5"})


def _csr_artifact(layout: LayoutType, sample_count: int, member_path: str) -> DatasetArtifact:
    return DatasetArtifact(
        path=member_path,
        format=_ZARR_FORMAT,
        dtype="float64",
        shape=(sample_count,),
        n_matrix_samples=sample_count,
        layout=layout,
        matrix_format=MatrixFormat.CSR,
    )


def _zarr_reader() -> SparseReader:
    return reader_for(_ZARR_FORMAT)


def describe_csr_matrix_group(group_dir: Path, *, member_path: str) -> DatasetArtifact:
    """Describe an already-written CSR zarr group for the manifest.

    The layout is read back from the group's members: only the MANY_MATRICES
    layout stores per-sample offsets, so their presence identifies it. This lets
    the dataset writer record the layout the stream wrote without needing the samples again.

    Args:
        group_dir: Directory of a CSR zarr group, once its stream is closed.
        member_path: Manifest path of the group, relative to the dataset root.

    Returns:
        The manifest descriptor with ``matrix_format=CSR``, the layout and sample count.
    """
    summary = _zarr_reader().summary(SparseLocation(path=group_dir))
    return _csr_artifact(summary.layout, summary.sample_count, member_path)


def open_csr_matrix_stream(
    dataset_format: DatasetFormat,
    container: Path,
    *,
    planned_samples: int,
    layout: LayoutType,
) -> SparseStreamWriter:
    """Open an incremental CSR matrix container that receives samples batch by batch.

    The caller chooses ``layout``, since a stream cannot see every sample in advance, and
    passes the exact sample count. After ``close`` returns, the caller records the matrix
    descriptor from the returned summary, or from ``describe_csr_matrix_group`` for zarr.

    Args:
        dataset_format: ``"zarr"`` (``container`` is the group directory) or ``"hdf5"``
            (``container`` is the file; the CSR members go in its ``matrix`` group, which is
            where the manifest addresses them).
        container: Group directory for zarr, or HDF5 file for hdf5. Replaced if present.
        planned_samples: Exact number of samples that will be written. Must be at least 1.
        layout: ``MANY_MATRICES`` for per-sample patterns, or ``SHARED_PATTERN`` when every
            sample has the first sample's pattern. A mismatching sample raises on write.

    Returns:
        A writer with ``write_batch(samples)`` and ``close() -> SparseSummary``.

    Raises:
        ValueError: If the format is not zarr or hdf5, or the plan is invalid.
    """
    if dataset_format not in _CSR_STREAM_FORMATS:
        raise ValueError(
            f"CSR storage supports zarr and hdf5; dataset_format={dataset_format!r} is not "
            "supported with matrix_format='csr'."
        )
    return open_stream_writer(
        dataset_format,
        SparseLocation(path=container),
        planned_samples=planned_samples,
        layout=layout,
    )
