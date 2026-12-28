"""`systems_frame`: the observation view with each system marked held out by its dataset's split."""

from __future__ import annotations

import polars as pl
import pytest

from neuralls.domain.solver.models.split_record import (
    DatasetSplitRecord,
    MatrixDisjoint,
    MatrixSeparation,
    SingleMatrixShared,
)
from neuralls.domain.solver.reporting.systems import (
    SYSTEMS_SCHEMA,
    MissingSplitRecordError,
    systems_frame,
)
from neuralls.shared.types import DatasetId, MatrixId
from tests.observation_support import DATASET

SPLIT_DIGEST = "sha256:" + "b" * 64
HELD_OUT_MATRICES = (3, 4)


def _record(dataset: DatasetId, separation: MatrixSeparation) -> DatasetSplitRecord:
    shared = isinstance(separation, SingleMatrixShared)
    return DatasetSplitRecord(
        dataset=dataset,
        split_digest=SPLIT_DIGEST,
        train_rows=4,
        validation_rows=0,
        test_rows=2,
        fit_matrix_ids=(MatrixId(1),) if shared else (MatrixId(1), MatrixId(2)),
        test_matrix_ids=(
            (MatrixId(1),) if shared else tuple(MatrixId(matrix) for matrix in HELD_OUT_MATRICES)
        ),
        separation=separation,
    )


@pytest.fixture
def disjoint_record() -> DatasetSplitRecord:
    """Matrices 1 and 2 fitted, 3 and 4 held out."""
    return _record(DATASET, MatrixDisjoint())


@pytest.fixture
def shared_record() -> DatasetSplitRecord:
    """A single-matrix split: only right-hand sides are held out."""
    return _record(DATASET, SingleMatrixShared(MatrixId(1)))


@pytest.fixture
def foreign_record() -> DatasetSplitRecord:
    return _record(DatasetId("other"), MatrixDisjoint())


def test_a_system_is_held_out_exactly_when_its_matrix_is_only_in_the_test_fold(
    unbalanced_observations: pl.DataFrame, disjoint_record: DatasetSplitRecord
) -> None:
    systems = systems_frame(unbalanced_observations, [disjoint_record])

    assert dict(systems.schema) == SYSTEMS_SCHEMA
    assert systems.drop("held_out").equals(unbalanced_observations)
    assert systems["held_out"].to_list() == [
        matrix in HELD_OUT_MATRICES for matrix in unbalanced_observations["matrix_id"]
    ]


def test_no_system_of_a_single_matrix_dataset_is_held_out(
    unbalanced_observations: pl.DataFrame, shared_record: DatasetSplitRecord
) -> None:
    systems = systems_frame(unbalanced_observations, [shared_record])

    assert systems["held_out"].to_list() == [False] * unbalanced_observations.height


def test_observations_of_a_dataset_without_a_split_record_are_refused(
    unbalanced_observations: pl.DataFrame, foreign_record: DatasetSplitRecord
) -> None:
    with pytest.raises(MissingSplitRecordError) as raised:
        systems_frame(unbalanced_observations, [foreign_record])

    assert raised.value.dataset == DATASET
