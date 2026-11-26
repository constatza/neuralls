"""Dataset persistence composition for generation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from loguru import logger

from neuralls.composition.generation.csr_streaming import write_csr_streamed
from neuralls.composition.generation.dense_streaming import write_dense_streamed
from neuralls.composition.generation.generation_log import log_strategy_rows
from neuralls.composition.solvers.parallel_tracing import tracing_solver
from neuralls.domain.generation.interfaces import TracingSolverCallable
from neuralls.domain.generation.provenance import describe_dataset_generation
from neuralls.domain.generation.sample_writer import StrategyRowCount
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.identity import StageIdentity
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.platform.storage.dataset_digest import (
    current_dataset_digest,
    dataset_content_digest,
    stat_digest,
)
from neuralls.platform.storage.dense_stream import STREAMED_DENSE_FORMATS
from neuralls.platform.storage.manifest_io import (
    load_dataset_manifest,
    read_dataset_manifest,
    save_dataset_manifest,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SERIAL_GENERATION_WORKERS
from neuralls.shared.device import ResourceUsage, track_resource_usage
from neuralls.shared.types import DatasetFormat, MatrixFormat, MatrixReplication, SparsityPattern

_GENERATION_DEVICE = torch.device("cpu")

type StreamedWriter = Callable[
    [SourceSpec, DatasetSpec, Path, DatasetFormat], tuple[StrategyRowCount, ...]
]

_TRACING_STRATEGIES = ("residuals", "cg_errors")


def _refuse_non_generation_format(dataset_format: DatasetFormat) -> None:
    """Reject formats that are readable but not generation outputs (npy)."""
    if dataset_format in STREAMED_DENSE_FORMATS:
        return
    supported = ", ".join(sorted(STREAMED_DENSE_FORMATS))
    raise ValueError(
        f"Dataset format '{dataset_format}' cannot be generated. "
        f"Supported generation formats: {supported}."
    )


def _guard_format_conflict(dataset_dir: Path, intended: DatasetFormat) -> None:
    manifest_path = dataset_dir / DATASET_MANIFEST_FILENAME
    if not manifest_path.exists():
        return
    # Only the raw format is read, so a manifest from an older version still guards
    # against a cross-format overwrite instead of failing to decode.
    try:
        existing = load_dataset_manifest(dataset_dir)["matrix"]["format"]
    except FileNotFoundError:
        return
    if existing != intended:
        raise ValueError(
            f"Dataset at '{dataset_dir}' was generated as format '{existing}'. "
            f"Cannot overwrite with format '{intended}'. "
            f"Delete the existing dataset directory first."
        )


class DatasetProvenanceMismatchError(ValueError):
    """The provenance of a written dataset disagrees with the samples it persisted."""

    def __init__(self, dataset_dir: Path, recorded_rows: int, persisted_rows: int | None) -> None:
        self.dataset_dir = dataset_dir
        self.recorded_rows = recorded_rows
        self.persisted_rows = persisted_rows
        super().__init__(
            f"Dataset at '{dataset_dir}' persisted "
            f"{'an unknown number of' if persisted_rows is None else persisted_rows} samples "
            f"but its provenance records {recorded_rows}."
        )


def _stamp_dataset_identity(
    dataset_dir: Path,
    identity: StageIdentity | None,
    *,
    generation_usage: ResourceUsage | None,
    presentation: DatasetPresentation,
) -> None:
    """Record digests, identity (when known) and provenance of the freshly written dataset.

    Runs after the storage backend has written both the arrays and the
    manifest. Until this stamp lands the manifest has no ``identity_key``, so a
    crash in between leaves a dataset that is regenerated, never trusted.

    Args:
        dataset_dir: Directory holding the dataset just written.
        identity: Generation identity to persist, or None for identity-less builds.
        generation_usage: Wall time/peak memory of the generation that just
            produced this dataset — stamped so a later consumer that skips
            regeneration can still charge this cost (see
            ``DatasetManifest.generation_duration_seconds``).
        presentation: The dataset's finished scientific presentation.

    Raises:
        DatasetProvenanceMismatchError: If the manifest records no sample count or one that
            differs from the rows the presentation says were generated.
    """
    manifest = read_dataset_manifest(dataset_dir)
    persisted_rows = manifest.matrix.logical_sample_count
    recorded_rows = presentation.generation.generated_rows
    if persisted_rows != recorded_rows:
        raise DatasetProvenanceMismatchError(dataset_dir, recorded_rows, persisted_rows)
    stamped = replace(
        manifest,
        provenance=presentation,
        content_digest=dataset_content_digest(dataset_dir),
        stat_digest=stat_digest(dataset_dir),
        identity_key=identity.key if identity is not None else None,
        identity_components=dict(identity.components) if identity is not None else None,
        generation_duration_seconds=(
            generation_usage.wall_time_seconds if generation_usage is not None else None
        ),
        generation_peak_memory_bytes=(
            generation_usage.peak_memory_bytes if generation_usage is not None else None
        ),
    )
    save_dataset_manifest(dataset_dir, stamped)


def is_dataset_reusable(dataset_dir: Path, identity: StageIdentity) -> bool:
    """Return True when dataset_dir holds a dataset generated under ``identity``.

    Requires the manifest to carry the same ``identity_key`` (a manifest without
    one is never trusted) and the artifacts' current content digest to equal the
    stamped one. Read-only.

    Args:
        dataset_dir: Candidate dataset directory.
        identity: Identity the dataset would be generated under now.

    Returns:
        True when regeneration can be skipped.
    """
    try:
        manifest = read_dataset_manifest(dataset_dir)
        if manifest.identity_key != identity.key or manifest.content_digest is None:
            return False
        return current_dataset_digest(dataset_dir) == manifest.content_digest
    except FileNotFoundError, ValueError:
        return False


def _streamed_writer_for(
    matrix_format: MatrixFormat,
    sparsity_pattern: SparsityPattern,
    matrix_replication: MatrixReplication,
) -> StreamedWriter:
    """The streamed writer for a matrix format.

    The sparsity pattern and the matrix replication only apply to CSR; the dense writer
    takes no layout argument.
    """
    match matrix_format:
        case MatrixFormat.DENSE:
            return write_dense_streamed
        case MatrixFormat.CSR:
            return partial(
                write_csr_streamed,
                sparsity_pattern=sparsity_pattern,
                matrix_replication=matrix_replication,
            )


def _with_default_solvers(spec: DatasetSpec, solver: TracingSolverCallable) -> DatasetSpec:
    """Layer the composition-provided tracing solver under the caller's overrides."""
    mixture = spec.mixture
    defaults = dict.fromkeys(_TRACING_STRATEGIES, solver)
    return replace(
        spec,
        mixture=replace(
            mixture,
            solver_overrides={**defaults, **(mixture.solver_overrides or {})},
        ),
    )


def build_dataset(
    source: SourceSpec,
    spec: DatasetSpec,
    dataset_dir: str,
    *,
    source_provenance: DatasetSourceProvenance,
    dataset_format: DatasetFormat = "hdf5",
    force: bool = False,
    identity: StageIdentity | None = None,
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    sparsity_pattern: SparsityPattern = SparsityPattern.RAGGED,
    matrix_replication: MatrixReplication = MatrixReplication.ONE_PER_BINDING,
    generation_workers: int = SERIAL_GENERATION_WORKERS,
) -> str:
    """Build a persisted dataset by streaming batches from the generator to storage.

    Skips regeneration when `dataset_dir` holds a dataset stamped with the same
    generation `identity` whose artifact content still matches its stamped
    digest, unless `force=True`. Without an `identity` nothing can be proven
    about an existing dataset, so it is always regenerated. Each fresh write
    stamps the identity and content/stat digests into the manifest after the
    commit rename.

    Args:
        source: Where the run reads its matrix/RHS/solution/parameter samples from.
        spec: How the dataset is assembled — strategy budgets, RNG controls,
            replacement policy and scaling.
        dataset_dir: Target directory for the persisted dataset.
        dataset_format: Storage format family; zarr or hdf5 (npy is refused).
        force: Regenerate even when a complete dataset already exists.
        identity: Generation identity used for reuse and stamped into the manifest.
        matrix_format: Storage format of the system matrices (``[output].matrix_format``).
        sparsity_pattern: Stored CSR layout (``[output].sparsity_pattern``); CSR only.
        matrix_replication: Stored CSR matrix copies (``[output].matrix_replication``);
            CSR only.
        source_provenance: Scientific description of the source problem. The manifest records
            it with every generation strategy's parameters, seed and realized row count.
        generation_workers: Processes that trace the CG trajectories; the rows do not
            depend on it.

    Returns:
        The `dataset_dir` that now holds the dataset.

    Raises:
        ValueError: If `dataset_format` is not a generation format, if an existing
            dataset was written in another format, or if a strategy count is open-ended.
        DatasetProvenanceMismatchError: If the rows the strategies wrote differ from the
            sample count the storage backend persisted.
    """
    _refuse_non_generation_format(dataset_format)
    dataset_path = Path(dataset_dir)
    _guard_format_conflict(dataset_path, dataset_format)
    if not force and identity is not None and is_dataset_reusable(dataset_path, identity):
        logger.info(f"Dataset already exists at '{dataset_dir}'; skipping regeneration.")
        return dataset_dir
    streamed_writer = _streamed_writer_for(matrix_format, sparsity_pattern, matrix_replication)
    # Generation stays on the CPU: numpy/scipy sampling, and the residual PCG
    # runs on CPU tensors (composition/solvers/torchalg_runner.py), so the
    # measurement must not report CUDA memory for work that never reaches it. The peak
    # memory is this process's; tracing worker processes are not counted.
    with (
        tracing_solver(generation_workers) as solver,
        track_resource_usage(_GENERATION_DEVICE) as usage,
    ):
        realized = streamed_writer(
            source, _with_default_solvers(spec, solver), dataset_path, dataset_format
        )
    log_strategy_rows(realized)
    # Stamped only after the commit rename: an interrupted run never gets an identity.
    _stamp_dataset_identity(
        dataset_path,
        identity,
        generation_usage=usage(),
        presentation=DatasetPresentation(
            source=source_provenance, generation=describe_dataset_generation(spec, realized)
        ),
    )
    return dataset_dir
