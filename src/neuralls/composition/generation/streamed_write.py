"""Shared skeleton for the streamed dense and CSR write paths.

Both ``dense_streaming.py`` and ``csr_streaming.py`` plan a batch stream, fail fast if its
row count isn't exact, write into a store that must be released (not closed cleanly) on
failure, and record the same run-level manifest facts save for the layout. This module holds
exactly those pieces so neither streaming module has to repeat them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

from neuralls.composition.generation.default_services import FS_ARCHIVE_SOURCE
from neuralls.composition.generation.generation_log import log_planned_notices
from neuralls.domain.generation.file_sources import MatrixReaders
from neuralls.domain.generation.orchestration import BatchStream, open_batch_stream
from neuralls.domain.generation.ports import ArrayStore
from neuralls.domain.generation.sample_writer import StrategyRowCount
from neuralls.domain.generation.scalar_aggregate import ScaleSummary
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.platform.storage.archive_source import CachingArchiveSource
from neuralls.platform.storage.dense_stream import StreamedManifestFacts
from neuralls.platform.storage.manifest import DatasetManifest, DatasetScaling
from neuralls.platform.storage.matrix_readers import read_dense_npy, read_matrix
from neuralls.shared.types import LayoutType, MatrixFormat, MatrixSampleId

_READERS = MatrixReaders(
    generic=partial(read_matrix, lazy=True),
    dense=partial(read_dense_npy, lazy=True),
)


@dataclass(frozen=True, slots=True)
class StreamedDataset:
    """What one streamed run left in the dataset directory: its arrays, not yet its manifest.

    Attributes:
        manifest: The manifest describing the arrays, not yet stamped or written.
        strategy_rows: Rows each strategy wrote, as recorded by the sample writer.
        matrix_digests: Digest of each raw matrix the rows bind, by matrix sample id. Not in the
            manifest: training reads that file, and which matrix is which is no input of it.
    """

    manifest: DatasetManifest
    strategy_rows: tuple[StrategyRowCount, ...]
    matrix_digests: Mapping[MatrixSampleId, MatrixDigest]


def open_prepared_stream(
    source: SourceSpec,
    spec: DatasetSpec,
    *,
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
) -> BatchStream:
    """Plan the run and reject an inexact row count before any store is opened.

    The run gets its own caching archive source, so files the bindings share load once
    and nothing loaded outlives the stream.
    """
    stream = open_batch_stream(
        source,
        spec,
        batch_size=spec.write_batch_size,
        matrix_format=matrix_format,
        readers=_READERS,
        archive_source=CachingArchiveSource(FS_ARCHIVE_SOURCE),
    )
    stream.plan.require_exact()
    log_planned_notices(stream)
    return stream


def release_after_failure(store: ArrayStore) -> None:
    """Close the store without masking the original error.

    A store that was never fully written reports itself incomplete on close; that is
    expected here, so the report is dropped in favour of the error being propagated.
    """
    try:
        store.close()
    except ValueError:
        return


def manifest_facts(
    spec: DatasetSpec, scale_summary: ScaleSummary, layout: LayoutType
) -> StreamedManifestFacts:
    """Run-level manifest facts common to both streaming paths; only ``layout`` differs."""
    return StreamedManifestFacts(
        scaling=DatasetScaling(
            scaling=spec.scaling,
            matrix_norm=scale_summary.matrix_norm,
            matrix_norm_type=spec.matrix_norm_type,
            matrix_scales=scale_summary.matrix_scales,
        ),
        layout=layout,
    )
