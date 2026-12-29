"""Which matrices a dataset's pinned split lets a fit read and which it holds out, by content.

A dataset's own split keeps each matrix id on one side, but says nothing of another dataset, nor
of one matrix the dataset holds under two ids: a method is evaluated on matrices it never saw
only if no matrix its fit could read is one the evaluation holds out. Matrix ids cannot show
that, since each dataset numbers its matrices itself, so the members are kept with the digest
of each raw matrix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.shared.digest import Digest
from neuralls.shared.types import DatasetId, MatrixId, MatrixSampleId


class MissingMatrixDigestError(LookupError):
    """A matrix of a dataset's split that the build took no digest of.

    Attributes:
        dataset: The dataset.
        matrix_id: The matrix.
    """

    def __init__(self, dataset: DatasetId, matrix_id: MatrixId) -> None:
        self.dataset = dataset
        self.matrix_id = matrix_id
        super().__init__(f"no digest of matrix {matrix_id} of dataset {dataset!r}")


@dataclass(frozen=True, slots=True)
class SharedMember:
    """One matrix a fit may read and an evaluation holds out, of two datasets or of one.

    Attributes:
        digest: The matrix.
        fit_ids: Its ids on the fit side, ascending.
        held_out_ids: Its ids on the held-out side, ascending.
    """

    digest: MatrixDigest
    fit_ids: tuple[MatrixId, ...]
    held_out_ids: tuple[MatrixId, ...]


class MatrixOnBothSidesError(ValueError):
    """A dataset that holds one matrix under several ids, on both sides of its split.

    The split keeps each matrix id on one side, so only the content shows that a method fitted
    on the dataset would be evaluated on a matrix it was fitted on.

    Attributes:
        shared: Each such matrix, with its ids on either side.
    """

    def __init__(self, shared: tuple[SharedMember, ...]) -> None:
        self.shared = shared
        first = shared[0]
        super().__init__(
            f"{len(shared)} of the matrices the split holds out are also ones a fit may read, "
            f"under other ids: for example held-out matrix {list(first.held_out_ids)} is matrix "
            f"{list(first.fit_ids)} of the fit folds. Give the dataset each matrix once."
        )


@dataclass(frozen=True, slots=True)
class MatrixMembers:
    """The matrices on each side of one dataset's pinned split, each with its digest.

    No matrix is on both sides, whatever its ids: such members cannot be constructed.

    Attributes:
        split: Content digest of the pinned split file they describe.
        fit: Every matrix with a row in the train or validation fold: all a fit of the dataset
            can read, whichever of the two folds it takes.
        held_out: Every matrix no fit fold holds. Empty for a single-matrix dataset, whose one
            matrix is in every fold and which holds out right-hand sides only.

    Raises:
        MatrixOnBothSidesError: A matrix of ``held_out`` is also in ``fit``.
    """

    split: Digest
    fit: Mapping[MatrixId, MatrixDigest]
    held_out: Mapping[MatrixId, MatrixDigest]

    def __post_init__(self) -> None:
        """Reject members of a split that does not separate its matrices by content."""
        shared = _in_both(self.fit, self.held_out)
        if shared:
            raise MatrixOnBothSidesError(shared)


def matrix_members(
    record: DatasetSplitRecord, digests: Mapping[MatrixSampleId, MatrixDigest]
) -> MatrixMembers:
    """The members of the split ``record`` describes, named by ``digests``.

    Args:
        record: The dataset's pinned split, matrix by matrix.
        digests: The digest of every raw matrix the dataset was built from, by the id its rows
            carry.

    Raises:
        MissingMatrixDigestError: A matrix of the split has no digest.
        MatrixOnBothSidesError: The split holds a matrix out under one id and gives it to the
            fit folds under another.
    """

    def named(matrix_ids: tuple[MatrixId, ...]) -> dict[MatrixId, MatrixDigest]:
        members: dict[MatrixId, MatrixDigest] = {}
        for matrix_id in matrix_ids:
            digest = digests.get(MatrixSampleId(matrix_id))
            if digest is None:
                raise MissingMatrixDigestError(record.dataset, matrix_id)
            members[matrix_id] = digest
        return members

    return MatrixMembers(
        split=record.split_digest,
        fit=named(record.fit_matrix_ids),
        held_out=named(record.held_out_matrix_ids()),
    )


def shared_members(fit: MatrixMembers, evaluation: MatrixMembers) -> tuple[SharedMember, ...]:
    """Every matrix in the fit folds of ``fit`` that ``evaluation`` holds out, by digest.

    Returns:
        The shared matrices, in the order of their first held-out id; empty when the two are
        disjoint.
    """
    return _in_both(fit.fit, evaluation.held_out)


def _in_both(
    fit: Mapping[MatrixId, MatrixDigest], held_out: Mapping[MatrixId, MatrixDigest]
) -> tuple[SharedMember, ...]:
    fit_ids, held_out_ids = _ids_by_digest(fit), _ids_by_digest(held_out)
    shared = (
        SharedMember(digest, fit_ids[digest], ids)
        for digest, ids in held_out_ids.items()
        if digest in fit_ids
    )
    return tuple(sorted(shared, key=lambda member: member.held_out_ids))


def _ids_by_digest(
    members: Mapping[MatrixId, MatrixDigest],
) -> dict[MatrixDigest, tuple[MatrixId, ...]]:
    ids: dict[MatrixDigest, list[MatrixId]] = {}
    for matrix_id, digest in members.items():
        ids.setdefault(digest, []).append(matrix_id)
    return {digest: tuple(sorted(matrix_ids)) for digest, matrix_ids in ids.items()}
