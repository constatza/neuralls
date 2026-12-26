"""Keep a shared dataset as it is while a run uses it or a build writes it.

Every checkout of a machine reads and writes one ``<processed>/<id>``, and DVC locks only its own
checkout, so one checkout can regenerate a dataset while another reads or regenerates it. Two
locks keep them apart:

- a build holds the dataset's ``build.lock`` from before its first change until its last
  (`lock_build`), so builds of one dataset never overlap;
- a run holds ``dataset.h5`` open for reading (`hold_datasets`), and a build asks for it for
  writing before its first change (`claim_from_readers`), so neither starts during the other.

A file system may not honour locks, so a run also checks, before it writes any output, that its
datasets are the ones it started on. Nothing keeps two builds apart there.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import h5py
from filelock import FileLock, Timeout

from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.manifest import DatasetVersion, manifest_path_for
from neuralls.platform.storage.manifest_io import read_dataset_version
from neuralls.platform.storage.split_store import FsSplitStore
from neuralls.shared.constants import REGENERATE_DATASETS_COMMAND, SPLIT_FILENAME
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason

BUILD_LOCK_FILENAME = "build.lock"
"""The empty file in a dataset directory whose lock a build of the dataset holds."""

_WINDOWS_LOCK_VIOLATION = "Win32 GetLastError() = 33"
"""How HDF5 reports ERROR_LOCK_VIOLATION: only in the message, with an ``errno`` of 0."""


class DatasetInUseError(RuntimeError):
    """Another process has the dataset open, so this one cannot use it now.

    Attributes:
        dataset_dir: The dataset directory.
    """

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        super().__init__(
            f"Another run has the dataset at '{dataset_dir}' open; run this again once it ends."
        )


class DatasetChangedError(RuntimeError):
    """The dataset was generated again while a run used it, so the run mixed two datasets.

    Attributes:
        dataset_dir: The dataset directory.
    """

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        super().__init__(
            f"Another run generated the dataset at '{dataset_dir}' while this one used it, so "
            "this run's output was discarded; run it again."
        )


def is_lock_refusal(error: OSError) -> bool:
    """Whether HDF5 refused to open a file because another process holds its lock.

    The one place that decides it, for every platform.
    """
    return isinstance(error, BlockingIOError) or _WINDOWS_LOCK_VIOLATION in str(error)


def _is_damage(error: OSError) -> bool:
    """Whether HDF5 could read the file but it is no whole HDF5 file, as a killed build leaves it.

    The operating system had nothing to say then, so the error has no ``errno``.
    """
    return error.errno is None


@contextmanager
def lock_build(dataset_dir: Path) -> Generator[None]:
    """Keep every other build of the dataset out until this one ends, however it ends.

    The lock is a file of its own because ``dataset.h5`` cannot be one: it may be missing or
    damaged, and a build closes it and opens it again. The operating system releases the lock of
    a killed build.

    Raises:
        DatasetInUseError: Another build of the dataset is running.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    try:
        held = FileLock(dataset_dir / BUILD_LOCK_FILENAME).acquire(timeout=0)
    except Timeout as error:
        raise DatasetInUseError(dataset_dir) from error
    with held:
        yield


def claim_from_readers(dataset_dir: Path) -> AbstractContextManager[object]:
    """Keep every run out of the dataset's ``dataset.h5``, or fail and change nothing.

    Opened for reading and writing, which asks for the exclusive lock but, unlike the mode a
    build writes with, does not empty the file first. A file that is missing, or damaged as a
    killed build leaves it, is in nobody's use and is there to be replaced, so nothing is locked.

    Raises:
        DatasetInUseError: A run has the file open.
        OSError: The file cannot be opened for writing, so a build could not replace it.
    """
    try:
        return h5py.File(dataset_dir / HDF5_FILENAME, "r+")
    except OSError as error:
        if is_lock_refusal(error):
            raise DatasetInUseError(dataset_dir) from error
        if isinstance(error, FileNotFoundError) or _is_damage(error):
            return nullcontext()
        raise


@dataclass(frozen=True, slots=True)
class _WrittenManifest:
    """One writing of a dataset's manifest file, which every build replaces before its data.

    Attributes:
        digest: Digest of the file.
        written_ns: When it was written. A build of an unchanged config can end with the same
            bytes it replaced, and a run that read the data meanwhile read a partial file.
    """

    digest: Digest
    written_ns: int


def _written_manifest(dataset_dir: Path) -> _WrittenManifest:
    path = manifest_path_for(dataset_dir)
    written_ns = path.stat().st_mtime_ns
    return _WrittenManifest(content_digest(path), written_ns)


@dataclass(frozen=True, slots=True)
class _HeldDataset:
    """A held dataset as it was when the run started.

    Attributes:
        manifest: Its manifest file. A build replaces it before it touches the data, so a
            build that has only begun is seen too.
        version: Its contents.
    """

    manifest: _WrittenManifest
    version: DatasetVersion


@dataclass(frozen=True, slots=True)
class DatasetHold:
    """The datasets a run reads, as they were when it started (`hold_datasets`)."""

    _started_on: Mapping[Path, _HeldDataset]

    def version(self, dataset_dir: Path) -> DatasetVersion:
        """The contents of the held dataset the run started on, for what the run makes of it."""
        return self._started_on[dataset_dir].version

    def versions(self) -> tuple[DatasetVersion, ...]:
        """`version` of every held dataset, in the order they were given."""
        return tuple(held.version for held in self._started_on.values())

    def require_unchanged(self, dataset_dir: Path) -> None:
        """Fail unless the held dataset is still the one the run started on.

        Raises:
            DatasetChangedError: Its manifest was written again, even with the same bytes, or
                its split is another one, or either is gone.
        """
        started_on = self._started_on[dataset_dir]
        try:
            now = (
                _written_manifest(dataset_dir),
                content_digest(dataset_dir / SPLIT_FILENAME),
            )
        except FileNotFoundError as error:
            raise DatasetChangedError(dataset_dir) from error
        if now != (started_on.manifest, started_on.version.split_digest):
            raise DatasetChangedError(dataset_dir)

    def require_all_unchanged(self) -> None:
        """`require_unchanged` for every held dataset."""
        for dataset_dir in self._started_on:
            self.require_unchanged(dataset_dir)


@contextmanager
def hold_datasets(dataset_dirs: Iterable[Path]) -> Generator[DatasetHold]:
    """Keep every dataset open for reading, so no generation can replace it until the run ends.

    Other readers still get in. Enter before the run reads anything of a dataset, and leave
    once its outputs are written; check the hold before writing them. Every file is opened
    before any digest is taken, so what the digests describe is already protected. A dataset
    without a ``dataset.h5`` (zarr, npy) has no lock and is only checked.

    Raises:
        DatasetInUseError: Another process is writing a dataset.
        StageInputsStale: A dataset has no manifest (`NOT_GENERATED`) or no pinned split
            (`SPLIT_MISSING`).
        DatasetGenerationIncompleteError: A dataset's last build did not finish.
        MissingDatasetProvenanceError: A dataset was written without a data digest.
    """
    held = tuple(dict.fromkeys(dataset_dirs))
    with ExitStack() as handles:
        for dataset_dir in held:
            if (dataset_dir / HDF5_FILENAME).exists():
                handles.enter_context(_open_for_reading(dataset_dir))
        yield DatasetHold({dataset_dir: _start_on(dataset_dir) for dataset_dir in held})


def _open_for_reading(dataset_dir: Path) -> h5py.File:
    try:
        return h5py.File(dataset_dir / HDF5_FILENAME, "r")
    except OSError as error:
        if is_lock_refusal(error):
            raise DatasetInUseError(dataset_dir) from error
        raise


def _start_on(dataset_dir: Path) -> _HeldDataset:
    """A finished dataset as it is now.

    The manifest file is recorded before the manifest is read, and compared after: a build that
    writes in between is refused here, not found at the end of the run. The split is parsed, so a
    malformed one is refused although nothing but the report may read it.
    """
    if not manifest_path_for(dataset_dir).is_file():
        raise StageInputsStale(
            StageInputsStaleReason.NOT_GENERATED,
            f"Dataset '{dataset_dir}' has not been generated: "
            f"run `{REGENERATE_DATASETS_COMMAND}` first.",
        )
    splits = FsSplitStore()
    splits.require(dataset_dir)
    manifest = _written_manifest(dataset_dir)
    version = read_dataset_version(dataset_dir)
    if _written_manifest(dataset_dir) != manifest:
        raise DatasetInUseError(dataset_dir)
    splits.read(dataset_dir)
    return _HeldDataset(manifest, version)
