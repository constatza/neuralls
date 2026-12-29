"""Composition of a streamed dense generation run: batches into SampleWriter into the store."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from numpy.typing import NDArray
from scipy.sparse import csr_array

from neuralls.composition.generation.generation_log import logged_batches, logged_scale_summary
from neuralls.composition.generation.streamed_write import (
    StreamedDataset,
    manifest_facts,
    open_prepared_stream,
    release_after_failure,
)
from neuralls.domain.generation.sample_writer import MatrixLookup, SampleWriter
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.storage.dense_stream import (
    dense_stream_manifest,
    open_dense_array_store,
)
from neuralls.shared.types import DatasetFormat, LayoutType, SystemMatrix


def write_dense_streamed(
    source: SourceSpec,
    spec: DatasetSpec,
    dataset_dir: Path,
    dataset_format: DatasetFormat,
) -> StreamedDataset:
    """Generate a dense dataset batch by batch into ``dataset_dir``.

    Memory is bounded by ``spec.write_batch_size`` rows plus one matrix, not by the dataset.
    Every file is written in place in ``dataset_dir`` (created if missing), overwriting the
    previous generation's: a data-root share refuses to delete or rename a file a past run
    opened, while it allows an in-place rewrite. If generation fails part-way, the error
    propagates and the next run overwrites the partial dataset; under DVC a stage that did not
    finish always reruns.

    Args:
        source: Where the run reads its samples from.
        spec: Strategy budgets, RNG controls, scaling and batch size.
        dataset_dir: Directory of the dataset.
        dataset_format: ``zarr`` or ``hdf5``.

    Returns:
        The arrays' manifest, for the build to write, and the rows each strategy wrote.

    Raises:
        ValueError: If the written rows differ from the plan.
    """
    stream = open_prepared_stream(source, spec)
    store = open_dense_array_store(dataset_dir, dataset_format)
    try:
        writer = SampleWriter(
            store,
            planned_rows=stream.plan.total_rows,
            matrix_for=_dense_lookup(stream.matrix_for),
            single_matrix=stream.single_matrix,
        )
        for batch in logged_batches(stream):
            writer.write_batch(batch)
        artifacts = writer.finalize()
    except BaseException:
        release_after_failure(store)
        raise
    layout = LayoutType.BROADCAST_SINGLE if stream.single_matrix else LayoutType.MANY_MATRICES
    scale_summary = logged_scale_summary(stream)
    manifest = dense_stream_manifest(
        dataset_format, artifacts, manifest_facts(spec, scale_summary, layout)
    )
    return StreamedDataset(manifest, artifacts.strategy_rows, scale_summary.matrix_digests)


def _dense_lookup(matrix_for: Callable[[int], SystemMatrix]) -> MatrixLookup:
    """Narrow the stream's matrix lookup to dense matrices, which the dense stores expect."""

    def dense_matrix_for(sample_id: int) -> NDArray:
        matrix = matrix_for(sample_id)
        if isinstance(matrix, csr_array):
            raise TypeError("Dense batch streaming received a sparse normalized matrix.")
        return matrix

    return dense_matrix_for
