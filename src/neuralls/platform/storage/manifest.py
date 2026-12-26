"""Typed manifest models and serialization for generated datasets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NewType

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, REGENERATE_DATASETS_COMMAND
from neuralls.shared.digest import Digest
from neuralls.shared.system_scaling import SystemScaling
from neuralls.shared.types import DatasetId, LayoutType, MatrixFormat, MatrixSampleId


@dataclass(frozen=True, slots=True)
class DatasetArtifact:
    """One persisted dataset artifact declared in the manifest."""

    path: str
    format: str
    dtype: str
    shape: tuple[int, ...]
    index: int | None = None
    n_matrix_samples: int | None = None
    key: str | None = None
    layout: LayoutType | None = None
    logical_sample_count: int | None = None
    matrix_format: MatrixFormat | None = None
    """Matrix storage format; None, when the manifest omits it, reads as dense."""


@dataclass(frozen=True, slots=True)
class DatasetScaling:
    """How a dataset's systems were scaled, stored in the manifest under ``scaling``.

    Attributes:
        scaling: The scaling every matrix of the dataset was generated with.
        matrix_norm: Norm of the first scaled matrix (representative).
        matrix_norm_type: Norm type of ``matrix_norm``.
        matrix_scales: Scale factor ``alpha`` of each matrix sample id; the stored matrix
            is the raw matrix divided by it.
    """

    scaling: SystemScaling
    matrix_norm: float
    matrix_norm_type: str
    matrix_scales: Mapping[MatrixSampleId, float]

    def for_matrix(self, matrix_id: MatrixSampleId) -> PersistedMatrixScaling:
        """The scaling of one stored matrix, by its matrix sample id.

        Raises:
            KeyError: If the dataset recorded no scale factor for ``matrix_id``.
        """
        alpha = self.matrix_scales.get(matrix_id)
        if alpha is None:
            raise KeyError(
                f"The dataset manifest records no scale factor for matrix {matrix_id}; "
                f"it has factors for {sorted(self.matrix_scales)}."
            )
        return PersistedMatrixScaling(scaling=self.scaling, alpha=alpha)


@dataclass(frozen=True, slots=True)
class PersistedMatrixScaling:
    """The scaling one stored matrix carries: the dataset's scaling and this matrix's factor.

    Attributes:
        scaling: The scaling the dataset was generated with.
        alpha: The factor this matrix was divided by; a raw RHS for it is divided by the same.
    """

    scaling: SystemScaling
    alpha: float


@dataclass(frozen=True, slots=True)
class DatasetStamp:
    """What a finished build says about the dataset it wrote.

    Attributes:
        presentation: Structured scientific description of the dataset: its source problem and
            every generation strategy.
        data: Content digest of the file (``dataset.h5``) or store (``dataset.zarr``) holding
            the arrays, so whatever is made from the dataset can name the data it read.
    """

    presentation: DatasetPresentation
    data: Digest


def dataset_id_of(dataset_dir: Path) -> DatasetId:
    """The id of the dataset generated into ``dataset_dir``.

    Generation writes a dataset to ``<data_dir>/<id>`` (`DataConfigFile.id`), so a dataset
    directory's name is the id its generation timing is kept under.
    """
    return DatasetId(dataset_dir.name)


@dataclass(frozen=True, slots=True)
class DatasetVersion:
    """Which contents of a dataset something was made from.

    A dataset is rebuilt in place, so its id alone does not tell the build that a trained model
    or a compare result used from the one that lies there now.

    Attributes:
        dataset: The dataset (`dataset_id_of`).
        data_digest: The digest its manifest records of its arrays (`DatasetStamp.data`).
        split_digest: Content digest of its pinned split file.
    """

    dataset: DatasetId
    data_digest: Digest
    split_digest: Digest


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Typed view over the dataset manifest contract.

    Every field is a function of the dataset config and the generated data, so two
    generations of one config write the same manifest bytes; the generation's timing is
    kept in the checkout's ``timings/`` instead (`platform/storage/generation_timing.py`).

    Attributes:
        stamp: The dataset's provenance and data digest, set once its arrays are written.
            None means the dataset has no scientific provenance and must be regenerated
            before it can be trained on, compared, or labelled.
    """

    matrix: DatasetArtifact
    rhs: DatasetArtifact
    solutions: DatasetArtifact
    scaling: DatasetScaling
    params: tuple[DatasetArtifact, ...] = ()
    row_kind: DatasetArtifact | None = None
    matrix_sample_index: DatasetArtifact | None = None
    stamp: DatasetStamp | None = None


class MissingDatasetProvenanceError(ValueError):
    """A dataset has no scientific provenance, so it cannot be described."""

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        super().__init__(
            f"Dataset at '{dataset_dir}' has no scientific provenance. Regenerate it with "
            f"`{REGENERATE_DATASETS_COMMAND}` (the dataset config needs a '[source] problem' "
            "name) so its source and generation parameters are recorded."
        )


class InvalidDatasetManifestError(ValueError):
    """A dataset manifest block is missing or malformed, e.g. a manifest from before a format change.

    Attributes:
        dataset_dir: The dataset whose manifest could not be read.
        field: The top-level manifest key whose block could not be decoded.
    """

    def __init__(self, dataset_dir: str | Path, field: str) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.field = field
        super().__init__(
            f"Dataset manifest at '{dataset_dir}' has a missing or malformed '{field}' block "
            f"(for example written by an older version). Regenerate it with "
            f"`{REGENERATE_DATASETS_COMMAND}`."
        )


@dataclass(frozen=True, slots=True)
class NotGenerated:
    """No build has written the dataset: its directory holds no manifest."""


BuildId = NewType("BuildId", str)
"""Names one run of a dataset build; random, so two builds of one config differ."""


@dataclass(frozen=True, slots=True)
class GenerationInProgress:
    """A build of the dataset started and has not finished.

    A build rewrites its dataset in place, so it first replaces the manifest with this state
    and writes the final manifest only once the dataset is written: a build that fails
    part-way leaves this state, never the previous build's manifest beside its partial files.

    Attributes:
        dataset_format: The storage format the build writes.
        build: The build. It finishes only while the manifest still names it, so of two
            builds of one dataset at once, the one whose mark was replaced fails.
    """

    dataset_format: str
    build: BuildId


type ManifestState = NotGenerated | GenerationInProgress | DatasetManifest
"""What a dataset directory's manifest says: no build, an unfinished build, or the dataset."""


class DatasetGenerationIncompleteError(ValueError):
    """A dataset whose last build did not finish, read as if it were a dataset.

    Attributes:
        dataset_dir: The dataset directory.
    """

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        super().__init__(
            f"The last build of the dataset at '{dataset_dir}' did not finish, so its files are "
            f"partial. Rebuild it with `{REGENERATE_DATASETS_COMMAND}`."
        )


def manifest_path_for(dataset_dir: str | Path) -> Path:
    """Return the canonical manifest path for a dataset directory.

    Args:
        dataset_dir: Dataset directory.

    Returns:
        Path to the manifest JSON file.
    """
    return Path(dataset_dir) / DATASET_MANIFEST_FILENAME
