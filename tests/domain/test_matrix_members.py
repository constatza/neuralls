"""`MatrixMembers`: a split's two sides named by content, and what two datasets share."""

from __future__ import annotations

import numpy as np
import pytest

from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.solver.models.matrix_members import (
    MatrixMembers,
    MissingMatrixDigestError,
    SharedMember,
    matrix_members,
    shared_members,
)
from neuralls.domain.solver.models.split_record import build_split_record
from neuralls.shared.types import DatasetId, MatrixId, MatrixSampleId

DATASET = DatasetId("ds")
SPLIT_DIGEST = "sha256:" + "a" * 64
A, B, C = (MatrixDigest(letter * 64) for letter in "abc")


def test_a_multi_matrix_split_names_each_side_by_digest() -> None:
    record = build_split_record(
        DATASET,
        SPLIT_DIGEST,
        train=(0, 1),
        validation=(2,),
        test=(3,),
        matrix_sample_index=np.array([5, 5, 7, 9]),
    )
    digests = {MatrixSampleId(5): A, MatrixSampleId(7): B, MatrixSampleId(9): C}

    assert matrix_members(record, digests) == MatrixMembers(
        fit={MatrixId(5): A, MatrixId(7): B}, held_out={MatrixId(9): C}
    )


def test_a_single_matrix_split_holds_no_matrix_out() -> None:
    record = build_split_record(
        DATASET,
        SPLIT_DIGEST,
        train=(0,),
        validation=(),
        test=(1,),
        matrix_sample_index=np.array([3, 3]),
    )

    assert matrix_members(record, {MatrixSampleId(3): A}) == MatrixMembers(
        fit={MatrixId(3): A}, held_out={}
    )


def test_a_split_matrix_without_a_digest_is_refused() -> None:
    record = build_split_record(
        DATASET,
        SPLIT_DIGEST,
        train=(0,),
        validation=(),
        test=(1,),
        matrix_sample_index=np.array([3, 4]),
    )

    with pytest.raises(MissingMatrixDigestError) as raised:
        matrix_members(record, {MatrixSampleId(3): A})

    assert (raised.value.dataset, raised.value.matrix_id) == (DATASET, MatrixId(4))


def test_shared_members_are_the_fit_matrices_the_evaluation_holds_out() -> None:
    """Ids differ between the datasets; a matrix on the same side of both is not shared."""
    fit = MatrixMembers(
        fit={MatrixId(0): A, MatrixId(1): B, MatrixId(2): A}, held_out={MatrixId(3): C}
    )
    evaluation = MatrixMembers(fit={MatrixId(10): B}, held_out={MatrixId(11): A, MatrixId(12): C})

    assert shared_members(fit, evaluation) == (
        SharedMember(A, fit_ids=(MatrixId(0), MatrixId(2)), held_out_ids=(MatrixId(11),)),
    )
