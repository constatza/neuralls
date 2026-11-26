"""Manifest-driven dataset readers and artifact resolution helpers."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import zarr
from scipy.sparse import csr_array

from neuralls.domain.solver.utils.validation import validate_ax_equals_b
from neuralls.platform.sparse_io.components import to_scipy
from neuralls.platform.sparse_io.protocol import SparseLocation
from neuralls.platform.sparse_io.registry import backend_for
from neuralls.platform.storage.manifest import (
    DatasetArtifact,
    DatasetScaling,
    PersistedMatrixScaling,
)
from neuralls.platform.storage.manifest_io import read_dataset_manifest
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, REGENERATE_DATASETS_COMMAND
from neuralls.shared.digest import RowSliceable
from neuralls.shared.enum_codecs import decode_row_kind_array
from neuralls.shared.types import LayoutType, MatrixFormat, MatrixSampleId, RowKind


@dataclass(frozen=True, slots=True)
class ResolvedDatasetArtifact:
    """Resolved on-disk artifact contract for one dataset array."""

    path: Path
    format: str
    dtype: str
    shape: tuple[int, ...]
    index: int | None = None
    n_matrix_samples: int | None = None
    key: str | None = None
    layout: LayoutType | None = None
    logical_sample_count: int | None = None
    matrix_format: MatrixFormat | None = None


@dataclass(frozen=True, slots=True)
class DatasetArtifacts:
    """Explicit resolved dataset contract used by storage readers."""

    root: Path
    manifest_path: Path
    matrix: ResolvedDatasetArtifact
    rhs: ResolvedDatasetArtifact
    solutions: ResolvedDatasetArtifact
    scaling: DatasetScaling
    params: tuple[ResolvedDatasetArtifact, ...] = ()
    row_kind: ResolvedDatasetArtifact | None = None
    matrix_sample_index: ResolvedDatasetArtifact | None = None


@dataclass(frozen=True, slots=True)
class DatasetPaths:
    """Resolved dataset artifact paths from the manifest."""

    root: Path
    manifest_path: Path
    rhs_path: Path
    solutions_path: Path
    matrix_path: Path
    parameter_paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class CanonicalTrainingTriplet:
    """One manifest-backed `(A, b, x)` dataset row with provenance."""

    matrix: csr_array
    rhs: np.ndarray
    lhs: np.ndarray
    sample_index: int
    matrix_index: MatrixSampleId
    row_kind: RowKind | None
    matrix_scaling: PersistedMatrixScaling


def _resolve_artifact(root: Path, artifact: DatasetArtifact) -> ResolvedDatasetArtifact:
    return ResolvedDatasetArtifact(
        path=root / artifact.path,
        format=artifact.format,
        dtype=artifact.dtype,
        shape=artifact.shape,
        index=artifact.index,
        n_matrix_samples=artifact.n_matrix_samples,
        key=artifact.key,
        layout=artifact.layout,
        logical_sample_count=artifact.logical_sample_count,
        matrix_format=artifact.matrix_format,
    )


def resolve_dataset_artifacts(dataset_dir: str | Path) -> DatasetArtifacts:
    """Resolve the explicit dataset artifact contract from the manifest."""
    root = Path(dataset_dir)
    try:
        manifest = read_dataset_manifest(root)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset manifest not found in '{root}'. "
            "Re-run the generation pipeline to produce a valid dataset."
        ) from None
    return DatasetArtifacts(
        root=root,
        manifest_path=root / DATASET_MANIFEST_FILENAME,
        matrix=_resolve_artifact(root, manifest.matrix),
        rhs=_resolve_artifact(root, manifest.rhs),
        solutions=_resolve_artifact(root, manifest.solutions),
        scaling=manifest.scaling,
        params=tuple(_resolve_artifact(root, artifact) for artifact in manifest.params),
        row_kind=_resolve_artifact(root, manifest.row_kind)
        if manifest.row_kind is not None
        else None,
        matrix_sample_index=(
            _resolve_artifact(root, manifest.matrix_sample_index)
            if manifest.matrix_sample_index is not None
            else None
        ),
    )


def resolve_dataset_paths(dataset_dir: str | Path) -> DatasetPaths:
    """Resolve dataset artifact paths from the manifest contract."""
    artifacts = resolve_dataset_artifacts(dataset_dir)
    return DatasetPaths(
        root=artifacts.root,
        manifest_path=artifacts.manifest_path,
        rhs_path=artifacts.rhs.path,
        solutions_path=artifacts.solutions.path,
        matrix_path=artifacts.matrix.path,
        parameter_paths=tuple(artifact.path for artifact in artifacts.params),
    )


def _load_sample(artifact: ResolvedDatasetArtifact, sample_index: int) -> np.ndarray:
    match artifact.format:
        case "npy":
            arr = np.load(artifact.path, mmap_mode="r")
            return np.asarray(arr[sample_index] if arr.ndim > 1 else arr, dtype=np.float64)
        case "zarr":
            arr = zarr.open_array(str(artifact.path), mode="r")
            data = arr[sample_index] if arr.ndim > 1 else arr[:]
            return np.asarray(data, dtype=np.float64)
        case "hdf5":
            if artifact.key is None:
                raise ValueError(f"HDF5 artifact at {artifact.path} is missing a required key")
            with h5py.File(str(artifact.path), "r") as f:
                ds = f[artifact.key]
                data = ds[sample_index] if ds.ndim > 1 else ds[:]  # type: ignore[index]
                return np.asarray(data, dtype=np.float64)
        case _:
            raise ValueError(f"Unsupported format {artifact.format!r} at {artifact.path}")


def _select_canonical_row(
    *,
    row_kinds: tuple[RowKind, ...] | None,
    sample_index: int | None,
    sample_count: int,
    require_standard: bool,
    dataset_dir: str | Path,
) -> tuple[int, RowKind | None]:
    """Resolve one row index under the active semantic row policy."""
    if sample_index is not None:
        if sample_index < 0 or sample_index >= sample_count:
            raise IndexError(
                f"sample_index={sample_index} out of range for {dataset_dir} "
                f"(available rows: 0..{sample_count - 1})."
            )
        row_kind = row_kinds[sample_index] if row_kinds is not None else None
        if require_standard and row_kind is RowKind.CG_INTERNAL:
            raise ValueError(
                f"sample_index={sample_index} is CG_INTERNAL and cannot be used "
                "with standard-row enforcement."
            )
        return sample_index, row_kind

    if row_kinds is None:
        if require_standard:
            raise ValueError(
                f"Dataset '{dataset_dir}' does not expose row_kind metadata; "
                "cannot select a canonical non-residual row."
            )
        return 0, None

    for index, row_kind in enumerate(row_kinds):
        if not require_standard or row_kind is RowKind.STANDARD:
            return index, row_kind
    raise ValueError(f"No canonical non-residual rows are available in dataset '{dataset_dir}'.")


class InconsistentMatrixStorageError(ValueError):
    """A dataset's stored matrix copies do not match its rows' matrix bindings.

    A dataset stores either one matrix copy per row or one copy per distinct matrix id
    (`MatrixReplication`). Any other copy count has no defined copy for a row, and guessing
    one would silently read the wrong matrix.
    """

    def __init__(
        self, dataset_dir: str | Path, *, stored_copies: int, rows: int, matrix_ids: int
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.stored_copies = stored_copies
        self.rows = rows
        self.matrix_ids = matrix_ids
        super().__init__(
            f"Dataset '{dataset_dir}' stores {stored_copies} matrix copies for {rows} rows "
            f"bound to {matrix_ids} matrix ids; expected one copy per row, or one copy per "
            f"matrix id. Regenerate it with `{REGENERATE_DATASETS_COMMAND}`."
        )


def matrix_row(
    matrix: ResolvedDatasetArtifact,
    bindings: np.ndarray,
    *,
    row_index: int,
    dataset_dir: str | Path,
) -> int:
    """Return the physical index into the stored matrix array for one dataset row.

    A matrix id is the sample id the generator bound the row to
    (`matrix_sample_index`); it names a matrix, not a storage position. The storage is
    derived from the stored copy count and the bindings, never from a layout flag: one
    copy per row puts each row's matrix at the row itself, and one copy per distinct id
    (`MatrixReplication.ONE_PER_BINDING`, and every single-matrix dataset) stores the ids in
    the order the rows first reference them. The two can only coincide when every row binds
    its own id, and then both put row ``i`` at ``i``, so no dataset is ambiguous. This is the
    only place an id is turned into a storage index.

    Args:
        matrix: The dataset's resolved matrix artifact.
        bindings: The matrix id bound to every dataset row.
        row_index: The dataset row whose matrix is wanted.
        dataset_dir: The dataset directory, for the error.

    Raises:
        InconsistentMatrixStorageError: If the stored copies match neither storage.
    """
    stored = matrix.shape[0] if matrix.shape else 0
    rows = bindings.shape[0]
    if stored == rows:
        return row_index
    ids, first_rows = np.unique(bindings, return_index=True)
    if stored != ids.size:
        raise InconsistentMatrixStorageError(
            dataset_dir, stored_copies=stored, rows=rows, matrix_ids=ids.size
        )
    stored_ids = bindings[np.sort(first_rows)]
    return int(np.flatnonzero(stored_ids == bindings[row_index])[0])


class MissingMatrixSampleIndexError(ValueError):
    """A dataset has no ``matrix_sample_index``, so a stored row cannot be mapped to its matrix id.

    Without the mapping a row index would have to be read as a matrix sample id, which picks
    the wrong per-matrix scale factor whenever ids and rows differ.
    """

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        super().__init__(
            f"Dataset '{dataset_dir}' has no matrix_sample_index, so its stored rows cannot be "
            f"mapped to matrix sample ids. Regenerate it with `{REGENERATE_DATASETS_COMMAND}`."
        )


def _matrix_bindings(artifacts: DatasetArtifacts, dataset_dir: str | Path) -> np.ndarray:
    """The matrix id generation bound every dataset row to.

    Raises:
        MissingMatrixSampleIndexError: If the dataset stores no ``matrix_sample_index``.
    """
    if artifacts.matrix_sample_index is None:
        raise MissingMatrixSampleIndexError(dataset_dir)
    bindings = _load_resolved_native(artifacts.matrix_sample_index).astype(np.int64, copy=False)
    return bindings.reshape(-1)


def _matrix_sample_id(
    bindings: np.ndarray, row_index: int, dataset_dir: str | Path
) -> MatrixSampleId:
    """The matrix sample id generation bound a dataset row to.

    Raises:
        IndexError: If the row has no binding.
    """
    if row_index >= bindings.shape[0]:
        raise IndexError(
            f"sample_index={row_index} has no matrix_sample_index binding in '{dataset_dir}'."
        )
    return MatrixSampleId(int(bindings[row_index]))


def resolve_canonical_training_triplet(
    dataset_dir: str | Path,
    sample_index: int | None,
    *,
    require_standard: bool = True,
) -> CanonicalTrainingTriplet:
    """Load one canonical manifest-backed `(matrix, rhs, lhs)` dataset row.

    When `sample_index` is omitted, the first STANDARD row is selected. The matrix and its
    scale factor follow the row's persisted `matrix_sample_index` binding.

    Raises:
        MissingMatrixSampleIndexError: If the dataset has no `matrix_sample_index`, so the
            row's matrix and its scale factor (keyed by matrix sample id) cannot be found.
    """
    artifacts = resolve_dataset_artifacts(dataset_dir)
    sample_count = read_training_sample_count(artifacts)
    row_kind_codes = load_optional_row_kind_codes(dataset_dir)
    row_kinds = decode_row_kind_array(row_kind_codes) if row_kind_codes is not None else None
    row_index, row_kind = _select_canonical_row(
        row_kinds=row_kinds,
        sample_index=sample_index,
        sample_count=sample_count,
        require_standard=require_standard,
        dataset_dir=dataset_dir,
    )
    bindings = _matrix_bindings(artifacts, dataset_dir)
    matrix_id = _matrix_sample_id(bindings, row_index, dataset_dir)
    matrix = _row_matrix(artifacts, bindings, row_index, dataset_dir)
    rhs = _load_sample(artifacts.rhs, row_index).reshape(-1)
    lhs = _load_sample(artifacts.solutions, row_index).reshape(-1)
    # STANDARD rows are genuine Ax=b pairs; CG_INTERNAL rows are CG
    # residual/correction pairs with no such relationship — only validate
    # the former. Checked here, on the raw dataset, before any comparison
    # logic runs, so generation-time corruption is caught at its source.
    if row_kind is None or row_kind is RowKind.STANDARD:
        validate_ax_equals_b(matrix, rhs, lhs)
    return CanonicalTrainingTriplet(
        matrix=matrix,
        rhs=rhs,
        lhs=lhs,
        sample_index=row_index,
        matrix_index=matrix_id,
        row_kind=row_kind,
        matrix_scaling=artifacts.scaling.for_matrix(matrix_id),
    )


def try_read_matrix_scaling(path: str | Path, row: int) -> PersistedMatrixScaling | None:
    """Return the persisted scaling of one row's matrix iff `path` is a dataset dir.

    Args:
        path: Candidate dataset directory or raw file path.
        row: Dataset row; its matrix id is read from the dataset's `matrix_sample_index`.

    Returns:
        The dataset's scaling with that matrix's scale factor, or `None` when `path`
        is not a directory (a raw/external file with no manifest).

    Raises:
        MissingMatrixSampleIndexError: If the dataset has no `matrix_sample_index`.
    """
    candidate = Path(path)
    if not candidate.is_dir():
        return None
    artifacts = resolve_dataset_artifacts(candidate)
    return artifacts.scaling.for_matrix(
        _matrix_sample_id(_matrix_bindings(artifacts, candidate), row, candidate)
    )


def _load_resolved(artifact: ResolvedDatasetArtifact) -> np.ndarray:
    match artifact.format:
        case "zarr":
            return np.asarray(zarr.open_array(str(artifact.path), mode="r"), dtype=np.float64)
        case "npy":
            return np.load(artifact.path).astype(np.float64, copy=False)
        case "hdf5":
            if artifact.key is None:
                raise ValueError(f"HDF5 artifact at {artifact.path} is missing a required key")
            with h5py.File(str(artifact.path), "r") as f:
                return np.asarray(f[artifact.key], dtype=np.float64)
        case _:
            raise ValueError(
                f"Unsupported dataset artifact format {artifact.format!r} at {artifact.path}"
            )


@contextmanager
def open_resolved_array(artifact: ResolvedDatasetArtifact) -> Generator[RowSliceable]:
    """Open one dataset artifact lazily, without coercing dtype or loading it.

    The yielded object supports axis-0 slicing, so callers can stream it in
    chunks. It is only valid inside the ``with`` block (HDF5 closes its file).

    Args:
        artifact (ResolvedDatasetArtifact): Artifact to open.

    Yields:
        RowSliceable: Lazy (memmap / zarr / h5py) view of the stored array.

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


def _load_resolved_native(artifact: ResolvedDatasetArtifact) -> np.ndarray:
    """Load one dataset artifact without coercing the dtype."""
    match artifact.format:
        case "zarr":
            return np.asarray(zarr.open_array(str(artifact.path), mode="r"))
        case "npy":
            return np.load(artifact.path)
        case "hdf5":
            if artifact.key is None:
                raise ValueError(f"HDF5 artifact at {artifact.path} is missing a required key")
            with h5py.File(str(artifact.path), "r") as f:
                return np.asarray(f[artifact.key])
        case _:
            raise ValueError(
                f"Unsupported dataset artifact format {artifact.format!r} at {artifact.path}"
            )


def load_dense_training_arrays(dataset_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load dense rhs and solution arrays from a manifest-driven dataset directory."""
    artifacts = resolve_dataset_artifacts(dataset_dir)
    return _load_resolved(artifacts.rhs), _load_resolved(artifacts.solutions)


def _read_csr_sample(artifact: ResolvedDatasetArtifact, sample_index: int) -> csr_array:
    """Read one CSR sample through the sparse backend registered for the artifact's format.

    The artifact's format name selects the backend, and the backend reads only
    the requested sample's components from its container. The layout is read
    from the container itself, so it cannot disagree with the stored members.
    """
    if artifact.matrix_format is not MatrixFormat.CSR:
        raise ValueError(f"Matrix artifact at {artifact.path} is not stored as CSR")
    reader, _ = backend_for(artifact.format)
    location = SparseLocation(path=artifact.path, key=artifact.key)
    return to_scipy(reader.read_sample(location, sample_index))


def iter_csr_samples(artifact: ResolvedDatasetArtifact) -> Iterator[csr_array]:
    """Every CSR sample of a matrix artifact, in order, through one opened container.

    Equal to ``_read_csr_sample`` at every index, without reopening the container and
    rereading its shape table once per sample.

    Raises:
        ValueError: If the artifact is not stored as CSR.
    """
    if artifact.matrix_format is not MatrixFormat.CSR:
        raise ValueError(f"Matrix artifact at {artifact.path} is not stored as CSR")
    reader, _ = backend_for(artifact.format)
    location = SparseLocation(path=artifact.path, key=artifact.key)
    return (to_scipy(sample) for sample in reader.iter_samples(location))


def _load_matrix_dense_sample(artifact: ResolvedDatasetArtifact, sample_index: int) -> np.ndarray:
    """Load one matrix sample as a dense ndarray, densifying CSR storage.

    Densification is explicit here because callers of this function need an ndarray.
    New code should use ``load_matrix_sparse_sample``.
    """
    if artifact.matrix_format is MatrixFormat.CSR:
        return _read_csr_sample(artifact, sample_index).toarray()
    return _load_sample(artifact, sample_index)


def load_matrix_sparse_sample(dataset_dir: str | Path, sample_index: int) -> csr_array:
    """Load one matrix sample as a ``csr_array`` from a manifest-driven dataset.

    CSR datasets are read directly. A dense dataset is converted to CSR after
    loading, so callers can use one return type for either storage.

    Args:
        dataset_dir: Dataset directory containing ``manifest.json``.
        sample_index: Physical matrix sample index.

    Returns:
        The matrix as a ``csr_array``.
    """
    artifact = resolve_dataset_artifacts(dataset_dir).matrix
    if artifact.matrix_format is MatrixFormat.CSR:
        return _read_csr_sample(artifact, sample_index)
    return csr_array(_load_sample(artifact, sample_index))


def _row_matrix(
    artifacts: DatasetArtifacts, bindings: np.ndarray, row: int, dataset_dir: str | Path
) -> csr_array:
    stored = matrix_row(artifacts.matrix, bindings, row_index=row, dataset_dir=dataset_dir)
    if artifacts.matrix.matrix_format is MatrixFormat.CSR:
        return _read_csr_sample(artifacts.matrix, stored)
    return csr_array(_load_sample(artifacts.matrix, stored))


def load_row_matrix(dataset_dir: str | Path, row: int) -> csr_array:
    """Load the matrix of one dataset row as a ``csr_array``, whatever the matrix storage.

    Args:
        dataset_dir: Dataset directory containing ``manifest.json``.
        row: Dataset row; its stored copy is found by ``matrix_row``.

    Raises:
        MissingMatrixSampleIndexError: If the dataset stores no ``matrix_sample_index``.
        IndexError: If the row is outside the dataset.
    """
    artifacts = resolve_dataset_artifacts(dataset_dir)
    bindings = _matrix_bindings(artifacts, dataset_dir)
    if not 0 <= row < bindings.shape[0]:
        raise IndexError(
            f"row={row} out of range for {dataset_dir} (available rows: 0..{bindings.shape[0] - 1})."
        )
    return _row_matrix(artifacts, bindings, row, dataset_dir)


def load_matrix_dense_sample(dataset_dir: str | Path, sample_index: int = 0) -> np.ndarray:
    """Load one dense matrix sample from a manifest-driven dataset directory.

    For CSR datasets this reads the sparse sample and calls ``.toarray()``,
    so the result is a full dense matrix.
    """
    return _load_matrix_dense_sample(resolve_dataset_artifacts(dataset_dir).matrix, sample_index)


def read_training_sample_count(paths: DatasetPaths | DatasetArtifacts) -> int:
    """Return the number of training samples without assuming a fixed layout."""
    if isinstance(paths, DatasetArtifacts):
        rhs_n = int(paths.rhs.shape[0])
        sol_n = int(paths.solutions.shape[0])
    else:
        artifacts = resolve_dataset_artifacts(paths.root)
        rhs_n = int(artifacts.rhs.shape[0])
        sol_n = int(artifacts.solutions.shape[0])
    if rhs_n != sol_n:
        raise ValueError(f"RHS and solutions sample counts must match, got {rhs_n} and {sol_n}")
    return rhs_n


def load_parameter_arrays(dataset_dir: str | Path) -> tuple[np.ndarray, ...]:
    """Load all manifest-declared parameter arrays eagerly."""
    artifacts = resolve_dataset_artifacts(dataset_dir)
    return tuple(_load_resolved(a) for a in artifacts.params)


def load_row_kind_codes(dataset_dir: str | Path) -> np.ndarray:
    """Load persisted compact row-kind semantic codes for a dataset."""
    artifact = resolve_dataset_artifacts(dataset_dir).row_kind
    if artifact is None:
        raise ValueError(
            f"Dataset '{dataset_dir}' does not expose row_kind metadata. Regenerate it first."
        )
    return _load_resolved_native(artifact).astype(np.uint8, copy=False).reshape(-1)


def load_optional_row_kind_codes(dataset_dir: str | Path) -> np.ndarray | None:
    """Load row-kind semantic codes when present, otherwise return None."""
    artifact = resolve_dataset_artifacts(dataset_dir).row_kind
    if artifact is None:
        return None
    return _load_resolved_native(artifact).astype(np.uint8, copy=False).reshape(-1)


def load_matrix_sample_index(dataset_dir: str | Path) -> np.ndarray:
    """Load persisted matrix-sample bindings for a dataset."""
    artifact = resolve_dataset_artifacts(dataset_dir).matrix_sample_index
    if artifact is None:
        raise ValueError(
            f"Dataset '{dataset_dir}' does not expose matrix_sample_index metadata. Regenerate it first."
        )
    return _load_resolved_native(artifact).astype(np.int64, copy=False).reshape(-1)


def load_standard_row_indices(
    dataset_dir: str | Path, require_standard: bool = True
) -> tuple[int, ...]:
    """List row indices that are STANDARD (safe for solver comparison)."""
    codes = load_row_kind_codes(dataset_dir)
    kinds = decode_row_kind_array(codes)
    if not require_standard:
        return tuple(range(len(kinds)))
    return tuple(index for index, kind in enumerate(kinds) if kind is RowKind.STANDARD)
