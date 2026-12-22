"""Dataset persistence composition for generation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import torch

from neuralls.composition.generation.csr_streaming import write_csr_streamed
from neuralls.composition.generation.default_services import make_solver
from neuralls.composition.generation.dense_streaming import write_dense_streamed
from neuralls.composition.generation.generation_log import log_strategy_rows
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable
from neuralls.domain.generation.provenance import describe_dataset_generation
from neuralls.domain.generation.sample_writer import StrategyRowCount
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.platform.storage.dense_stream import STREAMED_DENSE_FORMATS
from neuralls.platform.storage.generation_timing import DatasetGenerationTiming
from neuralls.platform.storage.manifest_io import (
    load_dataset_manifest,
    read_dataset_manifest,
    save_dataset_manifest,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.device import track_resource_usage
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


def _stamp_dataset_provenance(dataset_dir: Path, presentation: DatasetPresentation) -> None:
    """Record the provenance of the freshly written dataset.

    Runs after the storage backend has written both the arrays and the manifest.

    Args:
        dataset_dir: Directory holding the dataset just written.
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
    save_dataset_manifest(dataset_dir, replace(manifest, provenance=presentation))


@dataclass(frozen=True, slots=True)
class GeneratedDataset:
    """A dataset one generation wrote, and what that generation cost.

    Attributes:
        directory: The directory now holding the dataset.
        timing: Wall time and peak memory of the build; the caller keeps it outside the
            dataset directory, whose bytes must not depend on how long a build took.
    """

    directory: Path
    timing: DatasetGenerationTiming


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


def _with_default_solvers(spec: DatasetSpec, solver: FinalIterateSolverCallable) -> DatasetSpec:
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
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    sparsity_pattern: SparsityPattern = SparsityPattern.RAGGED,
    matrix_replication: MatrixReplication = MatrixReplication.ONE_PER_BINDING,
) -> GeneratedDataset:
    """Build a persisted dataset by streaming batches from the generator to storage.

    Always writes, replacing a dataset already at `dataset_dir`. The provenance is stamped
    into the manifest after the commit rename; the generation's cost is returned, not stored.

    Args:
        source: Where the run reads its matrix/RHS/solution/parameter samples from.
        spec: How the dataset is assembled — strategy budgets, RNG controls,
            replacement policy and scaling.
        dataset_dir: Target directory for the persisted dataset.
        dataset_format: Storage format family; zarr or hdf5 (npy is refused).
        matrix_format: Storage format of the system matrices (``[output].matrix_format``).
        sparsity_pattern: Stored CSR layout (``[output].sparsity_pattern``); CSR only.
        matrix_replication: Stored CSR matrix copies (``[output].matrix_replication``);
            CSR only.
        source_provenance: Scientific description of the source problem. The manifest records
            it with every generation strategy's parameters, seed and realized row count.

    Returns:
        The directory now holding the dataset and the build's wall time and peak memory.

    Raises:
        ValueError: If `dataset_format` is not a generation format, if an existing
            dataset was written in another format, or if a strategy count is open-ended.
        DatasetProvenanceMismatchError: If the rows the strategies wrote differ from the
            sample count the storage backend persisted.
    """
    _refuse_non_generation_format(dataset_format)
    dataset_path = Path(dataset_dir)
    _guard_format_conflict(dataset_path, dataset_format)
    streamed_writer = _streamed_writer_for(matrix_format, sparsity_pattern, matrix_replication)
    # Generation stays on the CPU: numpy/scipy sampling, and the residual PCG
    # runs on CPU tensors (composition/solvers/torchalg_runner.py), so the
    # measurement must not report CUDA memory for work that never reaches it.
    with track_resource_usage(_GENERATION_DEVICE) as usage:
        realized = streamed_writer(
            source, _with_default_solvers(spec, make_solver()), dataset_path, dataset_format
        )
    log_strategy_rows(realized)
    _stamp_dataset_provenance(
        dataset_path,
        DatasetPresentation(
            source=source_provenance, generation=describe_dataset_generation(spec, realized)
        ),
    )
    measured = usage()
    return GeneratedDataset(
        dataset_path,
        DatasetGenerationTiming(measured.wall_time_seconds, measured.peak_memory_bytes),
    )
