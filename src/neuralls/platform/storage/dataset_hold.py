"""Keep a shared dataset as it is while a run uses it.

Every checkout of a machine reads and writes one ``<processed>/<id>``, and DVC locks only its own
checkout, so one checkout can regenerate a dataset while another reads it. HDF5's file lock is
what both sides share: a generation asks for it before it changes any file.
"""

from __future__ import annotations

from pathlib import Path

import h5py

from neuralls.platform.storage.generation_formats import HDF5_FILENAME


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

    The one place that decides it: any other error means a damaged or unreadable file.
    """
    return isinstance(error, BlockingIOError)


def require_no_other_user(dataset_dir: Path) -> None:
    """Fail if another process has the dataset's ``dataset.h5`` open; change nothing.

    Opened for reading and writing, which asks for the exclusive lock but, unlike the mode a
    generation writes with, does not empty the file first. A file that is missing or does not
    open for any other reason, such as one a killed generation left half written, is in
    nobody's use and is there to be replaced.

    Raises:
        DatasetInUseError: Another process has the file open.
    """
    try:
        h5py.File(dataset_dir / HDF5_FILENAME, "r+").close()
    except OSError as error:
        if is_lock_refusal(error):
            raise DatasetInUseError(dataset_dir) from error
