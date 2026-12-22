"""`DatasetSplitRecord`: fit and test rows never overlap; matrices may overlap only when shared."""

from __future__ import annotations

import numpy as np
import pytest

from neuralls.domain.solver.models.split_record import (
    DatasetSplitRecord,
    MatrixDisjoint,
    SingleMatrixShared,
    build_split_record,
)
from neuralls.shared.types import DatasetId, MatrixId

DATASET = DatasetId("ds")
DIGEST = "sha256:" + "a" * 64


def test_single_matrix_dataset_shares_its_matrix_between_folds() -> None:
    record = build_split_record(
        DATASET,
        DIGEST,
        train=(0, 1, 2),
        validation=(3,),
        test=(4, 5),
        matrix_sample_index=np.zeros(6, dtype=np.int64),
    )

    assert record == DatasetSplitRecord(
        dataset=DATASET,
        split_digest=DIGEST,
        train_rows=3,
        validation_rows=1,
        test_rows=2,
        fit_matrix_ids=(MatrixId(0),),
        test_matrix_ids=(MatrixId(0),),
        separation=SingleMatrixShared(MatrixId(0)),
    )


def test_multi_matrix_dataset_holds_matrices_out() -> None:
    record = build_split_record(
        DATASET,
        DIGEST,
        train=(0, 1, 2, 3),
        validation=(4,),
        test=(5, 6, 7),
        matrix_sample_index=np.array([0, 0, 1, 1, 2, 3, 3, 4]),
    )

    assert record.separation == MatrixDisjoint()
    assert record.fit_matrix_ids == (MatrixId(0), MatrixId(1), MatrixId(2))
    assert record.test_matrix_ids == (MatrixId(3), MatrixId(4))


@pytest.mark.parametrize(
    ("train", "validation", "test", "matrix_sample_index", "match"),
    [
        pytest.param((0, 1), (), (1, 2), [0, 0, 0], "rows", id="row-in-fit-and-test"),
        pytest.param((0,), (1,), (1,), [0, 0], "rows", id="validation-row-in-test"),
        pytest.param((0, 2), (), (1, 3), [0, 0, 1, 1], "matrix", id="matrix-in-both-folds-of-many"),
        pytest.param((0,), (), (9,), [0, 0], "outside", id="row-outside-the-dataset"),
    ],
)
def test_an_overlapping_or_out_of_range_split_is_rejected(
    train: tuple[int, ...],
    validation: tuple[int, ...],
    test: tuple[int, ...],
    matrix_sample_index: list[int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_split_record(
            DATASET,
            DIGEST,
            train=train,
            validation=validation,
            test=test,
            matrix_sample_index=np.array(matrix_sample_index, dtype=np.int64),
        )
