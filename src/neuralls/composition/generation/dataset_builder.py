"""Dataset persistence composition for generation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PurePosixPath

import torch

from neuralls.composition.generation.csr_streaming import write_csr_streamed
from neuralls.composition.generation.default_services import make_solver
from neuralls.composition.generation.dense_streaming import write_dense_streamed
from neuralls.composition.generation.generation_log import log_strategy_rows
from neuralls.composition.generation.streamed_write import StreamedDataset
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable
from neuralls.domain.generation.provenance import describe_dataset_generation
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.platform.storage.dataset_hold import (
    DatasetChangedError,
    require_no_other_user,
)
from neuralls.platform.storage.dense_stream import STREAMED_DENSE_FORMATS
from neuralls.platform.storage.manifest import (
    DatasetManifest,
    DatasetStamp,
    GenerationInProgress,
)
from neuralls.platform.storage.manifest_io import (
    holds_mark,
    mark_generation_in_progress,
    save_dataset_manifest,
    stored_dataset_format,
)
from neuralls.shared.device import ResourceUsage, track_resource_usage
from neuralls.shared.digest import content_digest
from neuralls.shared.types import DatasetFormat, MatrixFormat, MatrixReplication, SparsityPattern

_GENERATION_DEVICE = torch.device("cpu")

type StreamedWriter = Callable[[SourceSpec, DatasetSpec, Path, DatasetFormat], StreamedDataset]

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
    """Refuse to rewrite a dataset, finished or not, in another storage format.

    Raises:
        ValueError: The dataset at ``dataset_dir`` is, or was being, written in another format.
    """
    existing = stored_dataset_format(dataset_dir)
    if existing is not None and existing != intended:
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


def _finish_dataset(
    dataset_dir: Path,
    manifest: DatasetManifest,
    presentation: DatasetPresentation,
    mark: GenerationInProgress,
) -> None:
    """Write the final manifest of the freshly written dataset, with its provenance and digest.

    Runs once the arrays are written. The build's own mark must still be the manifest: another
    build that started meanwhile wrote into the same files, so neither its data nor this
    build's is whole.

    Args:
        dataset_dir: Directory holding the arrays just written.
        manifest: The manifest describing them.
        presentation: The dataset's finished scientific presentation.
        mark: What this build marked the dataset with when it started.

    Raises:
        DatasetProvenanceMismatchError: If the manifest records no sample count or one that
            differs from the rows the presentation says were generated.
        DatasetChangedError: If another build has started on the dataset.
    """
    persisted_rows = manifest.matrix.logical_sample_count
    recorded_rows = presentation.generation.generated_rows
    if persisted_rows != recorded_rows:
        raise DatasetProvenanceMismatchError(dataset_dir, recorded_rows, persisted_rows)
    # Every array lies in one container: `dataset.h5`, or the zarr group `dataset.zarr`.
    container = PurePosixPath(manifest.rhs.path).parts[0]
    stamp = DatasetStamp(presentation, content_digest(dataset_dir / container))
    if not holds_mark(dataset_dir, mark):
        raise DatasetChangedError(dataset_dir)
    save_dataset_manifest(dataset_dir, replace(manifest, stamp=stamp))


@dataclass(frozen=True, slots=True)
class GeneratedDataset:
    """A dataset one generation wrote, and what that generation cost.

    Attributes:
        directory: The directory now holding the dataset.
        timing: Wall time and peak memory of the build; the caller keeps it outside the
            dataset directory, whose bytes must not depend on how long a build took.
    """

    directory: Path
    timing: ResourceUsage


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

    Always writes, replacing a dataset already at `dataset_dir` in place, unless another
    process still has it open: every checkout of the machine shares the directory, and opening
    the store empties the file even when a reader's lock then refuses it. So the lock is tried
    first, and a refused build changes no file. Before the store opens, the manifest is
    replaced by this build's `GenerationInProgress`; the final manifest, with the provenance
    and the data's digest, is written once the arrays are, and only if that mark is still
    there. A build that fails part-way, or that another build overtook, so leaves a dataset
    every reader refuses. The generation's cost is returned, not stored.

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
        DatasetInUseError: If another process has the existing dataset open; nothing changed.
        DatasetChangedError: If another build started on the dataset during this one.
    """
    _refuse_non_generation_format(dataset_format)
    dataset_path = Path(dataset_dir)
    _guard_format_conflict(dataset_path, dataset_format)
    streamed_writer = _streamed_writer_for(matrix_format, sparsity_pattern, matrix_replication)
    require_no_other_user(dataset_path)
    mark = mark_generation_in_progress(dataset_path, dataset_format)
    # Generation stays on the CPU: numpy/scipy sampling, and the residual PCG
    # runs on CPU tensors (composition/solvers/torchalg_runner.py), so the
    # measurement must not report CUDA memory for work that never reaches it.
    with track_resource_usage(_GENERATION_DEVICE) as usage:
        written = streamed_writer(
            source, _with_default_solvers(spec, make_solver()), dataset_path, dataset_format
        )
    log_strategy_rows(written.strategy_rows)
    _finish_dataset(
        dataset_path,
        written.manifest,
        DatasetPresentation(
            source=source_provenance,
            generation=describe_dataset_generation(spec, written.strategy_rows),
        ),
        mark,
    )
    return GeneratedDataset(dataset_path, usage())
