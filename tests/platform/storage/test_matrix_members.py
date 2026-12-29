"""The members file of a dataset reads back as written, and a missing or broken one is named."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.solver.models.matrix_members import MatrixMembers
from neuralls.platform.storage.matrix_members import (
    MATRIX_MEMBERS_FILENAME,
    InvalidMatrixMembersError,
    MissingMatrixMembersError,
    read_matrix_members,
    write_matrix_members,
)
from neuralls.shared.types import MatrixId

A, B = MatrixDigest("a" * 64), MatrixDigest("b" * 64)


@pytest.fixture
def members() -> MatrixMembers:
    return MatrixMembers(fit={MatrixId(12): A, MatrixId(3): B}, held_out={MatrixId(7): A})


def test_members_round_trip_with_the_same_bytes_whatever_their_order(
    tmp_path: Path, members: MatrixMembers
) -> None:
    path = write_matrix_members(tmp_path, members)
    written = path.read_bytes()
    reordered = MatrixMembers(fit=dict(sorted(members.fit.items())), held_out=members.held_out)

    assert (path, read_matrix_members(tmp_path)) == (tmp_path / MATRIX_MEMBERS_FILENAME, members)
    assert write_matrix_members(tmp_path, reordered).read_bytes() == written


def test_a_dataset_without_members_is_named(tmp_path: Path) -> None:
    with pytest.raises(MissingMatrixMembersError) as raised:
        read_matrix_members(tmp_path)

    assert raised.value.dataset_dir == tmp_path


@pytest.mark.parametrize(
    ("text", "detail"),
    [
        ("{", "not JSON: Expecting property name enclosed in double quotes"),
        ('{"fit": {}}', "expected the tables 'fit' and 'held_out'"),
        ('{"fit": [], "held_out": {}}', "'fit' is not a table"),
        ('{"fit": {"x": "' + "a" * 64 + '"}, "held_out": {}}', "'fit.x' is no matrix id"),
        ('{"fit": {"1": 5}, "held_out": {}}', "the digest of 'fit.1' is not text"),
        (
            '{"fit": {}, "held_out": {"1": "AB"}}',
            "'AB' is not a matrix digest of 64 lowercase hex digits",
        ),
    ],
)
def test_a_malformed_members_file_is_refused(tmp_path: Path, text: str, detail: str) -> None:
    path = tmp_path / MATRIX_MEMBERS_FILENAME
    path.write_text(text, encoding="utf-8")

    with pytest.raises(InvalidMatrixMembersError) as raised:
        read_matrix_members(tmp_path)

    assert (raised.value.path, raised.value.detail) == (path, detail)
