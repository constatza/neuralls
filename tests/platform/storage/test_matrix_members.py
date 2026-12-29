"""The members file of a dataset reads back as written, and a missing or broken one is named."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.solver.models.matrix_members import MatrixMembers
from neuralls.platform.storage.matrix_members import (
    MATRIX_MEMBERS_FILENAME,
    InvalidMatrixMembersError,
    MissingMatrixMembersError,
    StaleMatrixMembersError,
    read_matrix_members,
    write_matrix_members,
)
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import content_digest
from neuralls.shared.types import MatrixId

A, B, C = (MatrixDigest(letter * 64) for letter in "abc")


SPLIT = "sha256:" + "0" * 64


def _document(**changed: object) -> str:
    """A members file with some of its entries replaced."""
    return json.dumps({"split": SPLIT, "fit": {}, "held_out": {}} | changed)


@pytest.fixture
def pinned_split(tmp_path: Path) -> Path:
    """The split file of the dataset at ``tmp_path``."""
    path = tmp_path / SPLIT_FILENAME
    path.write_text("{}", encoding="utf-8")
    return path


@pytest.fixture
def members(pinned_split: Path) -> MatrixMembers:
    return MatrixMembers(
        content_digest(pinned_split),
        fit={MatrixId(12): A, MatrixId(3): B},
        held_out={MatrixId(7): C},
    )


def test_members_round_trip_with_the_same_bytes_whatever_their_order(
    tmp_path: Path, members: MatrixMembers
) -> None:
    path = write_matrix_members(tmp_path, members)
    written = path.read_bytes()
    reordered = replace(members, fit=dict(sorted(members.fit.items())))

    assert (path, read_matrix_members(tmp_path)) == (tmp_path / MATRIX_MEMBERS_FILENAME, members)
    assert write_matrix_members(tmp_path, reordered).read_bytes() == written


def test_a_dataset_without_members_is_named(tmp_path: Path) -> None:
    with pytest.raises(MissingMatrixMembersError) as raised:
        read_matrix_members(tmp_path)

    assert raised.value.dataset_dir == tmp_path


def test_members_of_another_split_than_the_pinned_one_are_refused(
    tmp_path: Path, members: MatrixMembers, pinned_split: Path
) -> None:
    write_matrix_members(tmp_path, members)
    pinned_split.write_text('{"train": [0]}', encoding="utf-8")

    with pytest.raises(StaleMatrixMembersError) as raised:
        read_matrix_members(tmp_path)

    assert (raised.value.dataset_dir, raised.value.recorded, raised.value.pinned) == (
        tmp_path,
        members.split,
        content_digest(pinned_split),
    )


@pytest.mark.parametrize(
    ("text", "detail"),
    [
        ("{", "not JSON: Expecting property name enclosed in double quotes"),
        (
            '{"fit": {}, "held_out": {}}',
            "expected 'split' and the tables 'fit' and 'held_out'",
        ),
        (_document(split=5), "'split' is not text"),
        (_document(split="AB"), "'AB' is not a sha256:<64 lowercase hex> digest"),
        (_document(fit=[]), "'fit' is not a table"),
        (_document(fit={"x": A.hex}), "'fit.x' is no matrix id"),
        (_document(fit={"1": 5}), "the digest of 'fit.1' is not text"),
        (
            _document(held_out={"1": "AB"}),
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
