"""`DatasetSplitRecord`: matrices may overlap between fit and test folds only when shared."""

from __future__ import annotations

import pytest

from neuralls.domain.solver.models.split_record import (
    DatasetSplitRecord,
    MatrixDisjoint,
    MatrixSeparation,
    SingleMatrixShared,
)
from neuralls.shared.digest import Digest
from neuralls.shared.types import DatasetId, MatrixId

DATASET = DatasetId("ds")
DIGEST: Digest = "sha256:" + "a" * 64


def _record(
    fit: tuple[int, ...], test: tuple[int, ...], separation: MatrixSeparation
) -> DatasetSplitRecord:
    return DatasetSplitRecord(
        dataset=DATASET,
        split_digest=DIGEST,
        train_rows=3,
        validation_rows=1,
        test_rows=2,
        fit_matrix_ids=tuple(MatrixId(i) for i in fit),
        test_matrix_ids=tuple(MatrixId(i) for i in test),
        separation=separation,
    )


@pytest.mark.parametrize(
    ("fit", "test", "separation"),
    [
        pytest.param((0,), (0,), SingleMatrixShared(MatrixId(0)), id="single-matrix-shared"),
        pytest.param((0, 1, 2), (3, 4), MatrixDisjoint(), id="matrices-held-out"),
    ],
)
def test_a_consistent_separation_is_accepted(
    fit: tuple[int, ...], test: tuple[int, ...], separation: MatrixSeparation
) -> None:
    assert _record(fit, test, separation).separation == separation


@pytest.mark.parametrize(
    ("fit", "test", "separation"),
    [
        pytest.param((0, 1), (0,), SingleMatrixShared(MatrixId(0)), id="shared-lists-others"),
        pytest.param((0, 1), (1, 2), MatrixDisjoint(), id="matrix-in-both-folds"),
    ],
)
def test_a_separation_the_matrix_sets_contradict_is_rejected(
    fit: tuple[int, ...], test: tuple[int, ...], separation: MatrixSeparation
) -> None:
    with pytest.raises(ValueError):
        _record(fit, test, separation)
