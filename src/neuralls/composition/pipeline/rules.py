"""Rules a stage's config must meet before the pipeline renderer writes the stage."""

from __future__ import annotations

from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.shared.types import DatasetFormat

PIPELINE_DATASET_FORMAT: DatasetFormat = "hdf5"
"""The one storage format a pipeline dataset stage writes.

Its outs are the fixed files ``dataset.h5``, ``split.json`` and ``manifest.json``: a zarr
or npy dataset is a directory tree whose files the stage could not name in advance.
"""


class NonHdf5DatasetError(ValueError):
    """A dataset config stores its dataset in a format other than HDF5.

    Attributes:
        dataset_id: The dataset config's id.
        dataset_format: The format it names.
    """

    def __init__(self, dataset_id: str, dataset_format: DatasetFormat) -> None:
        self.dataset_id = dataset_id
        self.dataset_format = dataset_format
        super().__init__(
            f"Dataset '{dataset_id}' is stored as {dataset_format!r}; a pipeline dataset "
            f"stage writes only {PIPELINE_DATASET_FORMAT!r}. Set [output] dataset_format = "
            f"{PIPELINE_DATASET_FORMAT!r}."
        )


def require_hdf5(config: DataConfigFile) -> DataConfigFile:
    """Return ``config`` when it stores its dataset as HDF5.

    Raises:
        NonHdf5DatasetError: It names another storage format.
    """
    if config.output.dataset_format != PIPELINE_DATASET_FORMAT:
        raise NonHdf5DatasetError(config.id, config.output.dataset_format)
    return config
