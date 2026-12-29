"""The members file of a dataset: which matrices its pinned split lets a fit read or holds out.

``members.json`` lies beside the split it describes and is written by the same build, between
the split and the final manifest, so a dataset whose manifest says it is finished has the
members of its own split. A build by code that writes no members leaves an earlier build's file
beside its own split, so the file names the split it describes and is refused beside another. It
is a file of its own, not part of the manifest, because training reads the manifest and must not
rerun when only this bookkeeping changes; compare and the report read it to check that no method
was fitted on a matrix it is evaluated on.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from neuralls.domain.matrix_identity import MalformedMatrixDigestError, MatrixDigest
from neuralls.domain.solver.models.matrix_members import MatrixMembers
from neuralls.platform.storage.split_store import FsSplitStore
from neuralls.platform.storage.text_files import TEXT_ENCODING, write_share_text
from neuralls.shared.constants import REGENERATE_DATASETS_COMMAND
from neuralls.shared.digest import Digest, MalformedDigestError, content_digest, parse_digest
from neuralls.shared.types import MatrixId

MATRIX_MEMBERS_FILENAME: Final = "members.json"
"""The members file inside a dataset directory."""

_SPLIT: Final = "split"
_FIT: Final = "fit"
_HELD_OUT: Final = "held_out"
_INDENT: Final = 1


class MissingMatrixMembersError(FileNotFoundError):
    """A dataset built before its members were recorded: build it again.

    Attributes:
        dataset_dir: The dataset directory.
    """

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        super().__init__(
            f"Dataset '{dataset_dir}' has no {MATRIX_MEMBERS_FILENAME}, so its matrices cannot "
            "be told from those of another dataset: rebuild it with "
            f"`{REGENERATE_DATASETS_COMMAND}`."
        )


class StaleMatrixMembersError(ValueError):
    """A members file that describes another split than the one pinned beside it.

    Attributes:
        dataset_dir: The dataset directory.
        recorded: The digest of the split the members are of.
        pinned: The digest of the pinned split.
    """

    def __init__(self, dataset_dir: Path, recorded: Digest, pinned: Digest) -> None:
        self.dataset_dir = dataset_dir
        self.recorded = recorded
        self.pinned = pinned
        super().__init__(
            f"The {MATRIX_MEMBERS_FILENAME} of dataset '{dataset_dir}' describes split "
            f"{recorded}, but the pinned split is {pinned}: rebuild the dataset with "
            f"`{REGENERATE_DATASETS_COMMAND}`."
        )


class InvalidMatrixMembersError(ValueError):
    """A members file that does not hold a split digest and two id-to-digest tables.

    Attributes:
        path: The members file.
        detail: What is wrong with it.
    """

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(
            f"Members file '{path}' is invalid ({detail}): rebuild the dataset with "
            f"`{REGENERATE_DATASETS_COMMAND}`."
        )


def matrix_members_path(dataset_dir: Path) -> Path:
    """Where the members file of the dataset at ``dataset_dir`` lies."""
    return dataset_dir / MATRIX_MEMBERS_FILENAME


def encode_matrix_members(members: MatrixMembers) -> str:
    """``members`` as JSON, one matrix per line in ascending id order.

    The text depends on the members alone, so a rebuild of an unchanged dataset writes the
    same bytes and DVC sees no change.
    """
    document = {
        _SPLIT: members.split,
        _FIT: _encode_table(members.fit),
        _HELD_OUT: _encode_table(members.held_out),
    }
    return json.dumps(document, indent=_INDENT)


def decode_matrix_members(text: str, path: Path) -> MatrixMembers:
    """The members ``text`` holds; ``path`` names the file in an error.

    Raises:
        InvalidMatrixMembersError: ``text`` is not JSON, lacks the split or a table or holds
            another key, an id that is no integer or a malformed digest.
        MatrixOnBothSidesError: The tables hold one matrix on both sides.
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise InvalidMatrixMembersError(path, f"not JSON: {error.msg}") from error
    if not isinstance(document, dict) or set(document) != {_SPLIT, _FIT, _HELD_OUT}:
        raise InvalidMatrixMembersError(
            path, f"expected '{_SPLIT}' and the tables '{_FIT}' and '{_HELD_OUT}'"
        )
    return MatrixMembers(
        split=_decode_split(document[_SPLIT], path),
        fit=_decode_table(document[_FIT], _FIT, path),
        held_out=_decode_table(document[_HELD_OUT], _HELD_OUT, path),
    )


def write_matrix_members(dataset_dir: Path, members: MatrixMembers) -> Path:
    """Write the members file of the dataset at ``dataset_dir`` in place; return its path.

    In place, like the split and the manifest: a data-root share refuses to rename over a
    file a past run opened.
    """
    path = matrix_members_path(dataset_dir)
    write_share_text(path, encode_matrix_members(members))
    return path


def read_matrix_members(dataset_dir: Path) -> MatrixMembers:
    """The members of the pinned split of the dataset at ``dataset_dir``.

    Raises:
        MissingMatrixMembersError: The dataset has no members file.
        StageInputsStale: The dataset has no pinned split.
        StaleMatrixMembersError: The members are of another split than the pinned one.
        Every error of `decode_matrix_members`.
    """
    path = matrix_members_path(dataset_dir)
    try:
        text = path.read_text(encoding=TEXT_ENCODING)
    except FileNotFoundError as error:
        raise MissingMatrixMembersError(dataset_dir) from error
    members = decode_matrix_members(text, path)
    pinned = content_digest(FsSplitStore().require(dataset_dir))
    if members.split != pinned:
        raise StaleMatrixMembersError(dataset_dir, members.split, pinned)
    return members


def _encode_table(table: Mapping[MatrixId, MatrixDigest]) -> dict[str, str]:
    return {str(matrix_id): table[matrix_id].hex for matrix_id in sorted(table)}


def _decode_split(value: object, path: Path) -> Digest:
    if not isinstance(value, str):
        raise InvalidMatrixMembersError(path, f"'{_SPLIT}' is not text")
    try:
        return parse_digest(value)
    except MalformedDigestError as error:
        raise InvalidMatrixMembersError(path, str(error)) from error


def _decode_table(table: object, name: str, path: Path) -> dict[MatrixId, MatrixDigest]:
    if not isinstance(table, dict):
        raise InvalidMatrixMembersError(path, f"'{name}' is not a table")
    members: dict[MatrixId, MatrixDigest] = {}
    for key, value in table.items():
        if not isinstance(value, str):
            raise InvalidMatrixMembersError(path, f"the digest of '{name}.{key}' is not text")
        try:
            members[MatrixId(int(key))] = MatrixDigest(value)
        except MalformedMatrixDigestError as error:
            raise InvalidMatrixMembersError(path, str(error)) from error
        except ValueError as error:
            raise InvalidMatrixMembersError(path, f"'{name}.{key}' is no matrix id") from error
    return members
