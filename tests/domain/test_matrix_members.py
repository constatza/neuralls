"""`MatrixMembers`: a split's two sides named by content, and what two datasets share."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pytest

from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.solver.models.matrix_members import (
    MatrixMembers,
    MatrixOnBothSidesError,
    MissingMatrixDigestError,
    SharedMember,
    matrix_members,
    shared_members,
)
from neuralls.domain.solver.models.split_record import DatasetSplitRecord, build_split_record
from neuralls.shared.digest import Digest
from neuralls.shared.types import DatasetId, MatrixId, MatrixSampleId

DATASET = DatasetId("ds")
SPLIT = Digest("sha256:" + "a" * 64)
A, B, C = (MatrixDigest(letter * 64) for letter in "abc")

type SplitOf = Callable[..., DatasetSplitRecord]


@pytest.fixture
def split_of() -> SplitOf:
    """The record of a split whose rows bind the given matrices, the last row held out."""

    def _split_of(*matrix_ids: int) -> DatasetSplitRecord:
        *fit, held_out = range(len(matrix_ids))
        return build_split_record(
            DATASET,
            SPLIT,
            train=fit[:1],
            validation=fit[1:],
            test=(held_out,),
            matrix_sample_index=np.array(matrix_ids),
        )

    return _split_of


@pytest.fixture
def digests() -> Mapping[MatrixSampleId, MatrixDigest]:
    """Matrices 0 and 3 are one matrix under two ids."""
    return {MatrixSampleId(index): digest for index, digest in enumerate((A, B, C, A))}


@pytest.fixture
def fit() -> MatrixMembers:
    return MatrixMembers(
        SPLIT,
        fit={MatrixId(0): A, MatrixId(1): B, MatrixId(2): A},
        held_out={MatrixId(3): C},
    )


@pytest.fixture
def evaluation() -> MatrixMembers:
    """Holds out matrix A of ``fit``, and C as ``fit`` does; its ids are its own."""
    return MatrixMembers(SPLIT, fit={MatrixId(10): B}, held_out={MatrixId(11): A, MatrixId(12): C})


@pytest.mark.parametrize(
    ("matrix_ids", "expected"),
    [
        ((0, 1, 2), MatrixMembers(SPLIT, {MatrixId(0): A, MatrixId(1): B}, {MatrixId(2): C})),
        ((0, 0, 0), MatrixMembers(SPLIT, {MatrixId(0): A}, {})),
    ],
    ids=["multi-matrix", "single-matrix-holds-none-out"],
)
def test_a_split_names_the_matrices_of_each_side_by_digest(
    split_of: SplitOf,
    digests: Mapping[MatrixSampleId, MatrixDigest],
    matrix_ids: tuple[int, ...],
    expected: MatrixMembers,
) -> None:
    assert matrix_members(split_of(*matrix_ids), digests) == expected


def test_a_split_matrix_without_a_digest_is_refused(
    split_of: SplitOf, digests: Mapping[MatrixSampleId, MatrixDigest]
) -> None:
    with pytest.raises(MissingMatrixDigestError) as raised:
        matrix_members(split_of(0, 9), digests)

    assert (raised.value.dataset, raised.value.matrix_id) == (DATASET, MatrixId(9))


def test_one_matrix_under_two_ids_on_both_sides_of_a_split_is_refused(
    split_of: SplitOf, digests: Mapping[MatrixSampleId, MatrixDigest]
) -> None:
    with pytest.raises(MatrixOnBothSidesError) as raised:
        matrix_members(split_of(0, 1, 3), digests)

    assert raised.value.shared == (
        SharedMember(A, fit_ids=(MatrixId(0),), held_out_ids=(MatrixId(3),)),
    )


def test_shared_members_are_the_fit_matrices_the_evaluation_holds_out(
    fit: MatrixMembers, evaluation: MatrixMembers
) -> None:
    """Ids differ between the datasets; a matrix on the same side of both is not shared."""
    assert shared_members(fit, evaluation) == (
        SharedMember(A, fit_ids=(MatrixId(0), MatrixId(2)), held_out_ids=(MatrixId(11),)),
    )
