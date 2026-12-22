"""What a dataset's pinned split held out, checkable without the dataset directory."""

from __future__ import annotations

from dataclasses import dataclass

from neuralls.shared.digest import Digest
from neuralls.shared.types import DatasetId, MatrixId


@dataclass(frozen=True, slots=True)
class SingleMatrixShared:
    """The dataset's one matrix is in every fold by construction; only RHS rows are held out."""

    matrix_id: MatrixId


@dataclass(frozen=True, slots=True)
class MatrixDisjoint:
    """No matrix of the fit folds appears in the test fold."""


type MatrixSeparation = SingleMatrixShared | MatrixDisjoint


@dataclass(frozen=True, slots=True)
class DatasetSplitRecord:
    """One dataset's pinned split: its digest, fold sizes and the matrices on each side.

    Attributes:
        dataset: Dataset registry id.
        split_digest: Content digest of the pinned split file.
        train_rows: Rows in the train fold.
        validation_rows: Rows in the validation fold.
        test_rows: Rows in the test fold.
        fit_matrix_ids: Matrices with a row in the train or validation fold, ascending.
        test_matrix_ids: Matrices with a row in the test fold, ascending.
        separation: How the two matrix sets relate; checked against them on construction.
    """

    dataset: DatasetId
    split_digest: Digest
    train_rows: int
    validation_rows: int
    test_rows: int
    fit_matrix_ids: tuple[MatrixId, ...]
    test_matrix_ids: tuple[MatrixId, ...]
    separation: MatrixSeparation

    def __post_init__(self) -> None:
        """Reject a separation claim the matrix sets contradict."""
        match self.separation:
            case SingleMatrixShared(matrix_id=shared):
                if not set(self.fit_matrix_ids) | set(self.test_matrix_ids) <= {shared}:
                    raise ValueError(f"single-matrix dataset {self.dataset!r} lists other matrices")
            case MatrixDisjoint():
                overlap = set(self.fit_matrix_ids) & set(self.test_matrix_ids)
                if overlap:
                    raise ValueError(
                        f"matrix ids {sorted(overlap)} of dataset {self.dataset!r} are in both "
                        "the fit and test folds"
                    )
