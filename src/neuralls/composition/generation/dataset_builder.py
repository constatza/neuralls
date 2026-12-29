"""Dataset persistence composition for generation."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PurePosixPath

import torch

from neuralls.composition.generation.csr_streaming import write_csr_streamed
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.default_solver import make_solver
from neuralls.composition.generation.dense_streaming import write_dense_streamed
from neuralls.composition.generation.generation_log import log_strategy_rows
from neuralls.composition.generation.split_pinning import pin_split, plan_split
from neuralls.composition.generation.split_records import pinned_split_record
from neuralls.composition.generation.streamed_write import StreamedDataset
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable
from neuralls.domain.generation.provenance import describe_dataset_generation
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.domain.solver.models.matrix_members import matrix_members
from neuralls.platform.config.models.data_models import SplitConfig
from neuralls.platform.storage.dataset_hold import claim_from_readers, lock_build
from neuralls.platform.storage.dataset_readers import load_described_matrix_sample_index
from neuralls.platform.storage.dense_stream import STREAMED_DENSE_FORMATS
from neuralls.platform.storage.manifest import (
    DatasetManifest,
    DatasetStamp,
)
from neuralls.platform.storage.manifest_io import (
    mark_generation_in_progress,
    save_dataset_manifest,
    stored_dataset_format,
)
from neuralls.platform.storage.matrix_members import write_matrix_members
from neuralls.shared.device import ResourceUsage, track_resource_usage
from neuralls.shared.digest import content_digest
from neuralls.shared.types import (
    DatasetFormat,
    MatrixFormat,
    MatrixReplication,
    MatrixSampleId,
    SparsityPattern,
)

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


@dataclass(frozen=True, slots=True)
class DatasetBuild:
    """A started build (`start_build`): no other build writes its dataset, and no run accepts it.

    Attributes:
        directory: The dataset directory.
        dataset_format: The storage format the build writes; zarr or hdf5.
    """

    directory: Path
    dataset_format: DatasetFormat


@contextmanager
def start_build(dataset_dir: Path, dataset_format: DatasetFormat) -> Generator[DatasetBuild]:
    """Lock the dataset for one build and mark it unfinished, or refuse and change nothing.

    Every checkout of the machine shares the directory. The lock is held until the block ends,
    and runs are kept out while the mark replaces the manifest, after which they refuse the
    dataset by it. A build that stops at any later point so leaves a dataset every reader
    refuses and the next build replaces.

    Args:
        dataset_dir: The dataset's directory; created if missing.
        dataset_format: Storage format family; zarr or hdf5 (npy is refused).

    Raises:
        ValueError: `dataset_format` is not a generation format, or an existing dataset was
            written in another one.
        DatasetInUseError: Another build of the dataset is running, or a run has it open.
    """
    _refuse_non_generation_format(dataset_format)
    with lock_build(dataset_dir):
        _guard_format_conflict(dataset_dir, dataset_format)
        with claim_from_readers(dataset_dir):
            mark_generation_in_progress(dataset_dir, dataset_format)
        yield DatasetBuild(dataset_dir, dataset_format)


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
    split: SplitConfig,
    matrix_digests: Mapping[MatrixSampleId, MatrixDigest],
) -> None:
    """Pin the freshly written dataset's split, record its members, then write its final manifest.

    Runs once the arrays are written. The manifest is last, so a build stopped before it leaves
    the mark of an unfinished build and never new data that looks finished beside an older split
    or the members of one.

    Args:
        dataset_dir: Directory holding the arrays just written.
        manifest: The manifest describing them.
        presentation: The dataset's finished scientific presentation.
        split: The partition to pin for the arrays' matrix bindings.
        matrix_digests: Digest of each raw matrix the arrays were built from, by the id the
            rows carry.

    Raises:
        DatasetProvenanceMismatchError: If the manifest records no sample count or one that
            differs from the rows the presentation says were generated.
        MissingMatrixDigestError: A matrix of the split has no digest.
    """
    persisted_rows = manifest.matrix.logical_sample_count
    recorded_rows = presentation.generation.generated_rows
    if persisted_rows != recorded_rows:
        raise DatasetProvenanceMismatchError(dataset_dir, recorded_rows, persisted_rows)
    # Every array lies in one container: `dataset.h5`, or the zarr group `dataset.zarr`.
    container = PurePosixPath(manifest.rhs.path).parts[0]
    stamp = DatasetStamp(presentation, content_digest(dataset_dir / container))
    matrix_sample_index = load_described_matrix_sample_index(dataset_dir, manifest)
    planned = plan_split(matrix_sample_index, split)
    pin_split(dataset_dir, planned, split, FS_SPLIT_STORE)
    record = pinned_split_record(dataset_dir, planned, matrix_sample_index, FS_SPLIT_STORE)
    write_matrix_members(dataset_dir, matrix_members(record, matrix_digests))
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
    build: DatasetBuild,
    *,
    source_provenance: DatasetSourceProvenance,
    split: SplitConfig,
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    sparsity_pattern: SparsityPattern = SparsityPattern.RAGGED,
    matrix_replication: MatrixReplication = MatrixReplication.ONE_PER_BINDING,
) -> GeneratedDataset:
    """Build a persisted dataset by streaming batches from the generator to storage.

    Always writes, replacing a dataset already there in place. The arrays come first, then the
    split, the members of each side of it by matrix digest, then the final manifest with the
    provenance and the data's digest. The generation's
    cost is returned, not stored.

    Args:
        source: Where the run reads its matrix/RHS/solution/parameter samples from.
        spec: How the dataset is assembled — strategy budgets, RNG controls,
            replacement policy and scaling.
        build: The started build of the dataset to write.
        matrix_format: Storage format of the system matrices (``[output].matrix_format``).
        sparsity_pattern: Stored CSR layout (``[output].sparsity_pattern``); CSR only.
        matrix_replication: Stored CSR matrix copies (``[output].matrix_replication``);
            CSR only.
        source_provenance: Scientific description of the source problem. The manifest records
            it with every generation strategy's parameters, seed and realized row count.
        split: The dataset config's ``[split]`` section: the partition pinned with the data.

    Returns:
        The directory now holding the dataset and the build's wall time and peak memory.

    Raises:
        ValueError: If a strategy count is open-ended.
        DatasetProvenanceMismatchError: If the rows the strategies wrote differ from the
            sample count the storage backend persisted.
    """
    streamed_writer = _streamed_writer_for(matrix_format, sparsity_pattern, matrix_replication)
    # Generation stays on the CPU: numpy/scipy sampling, and the residual PCG
    # runs on CPU tensors (composition/solvers/torchalg_runner.py), so the
    # measurement must not report CUDA memory for work that never reaches it.
    with track_resource_usage(_GENERATION_DEVICE) as usage:
        written = streamed_writer(
            source,
            _with_default_solvers(spec, make_solver()),
            build.directory,
            build.dataset_format,
        )
    log_strategy_rows(written.strategy_rows)
    _finish_dataset(
        build.directory,
        written.manifest,
        DatasetPresentation(
            source=source_provenance,
            generation=describe_dataset_generation(spec, written.strategy_rows),
        ),
        split,
        written.matrix_digests,
    )
    return GeneratedDataset(build.directory, usage())
