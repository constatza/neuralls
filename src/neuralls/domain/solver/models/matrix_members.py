"""Which matrices a dataset's pinned split lets a fit read and which it holds out, by content.

A dataset's own split keeps its folds apart, but says nothing of another dataset: a method
fitted on one dataset and evaluated on another is separated only if no matrix the fit could
read is one the evaluation holds out. Matrix ids cannot show that, since each dataset numbers
its matrices itself, so the members are kept with the digest of each raw matrix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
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
class MatrixMembers:
    """The matrices on each side of one dataset's pinned split, each with its digest.

    Attributes:
        fit: Every matrix with a row in the train or validation fold: all a fit of the dataset
            can read, whichever of the two folds it takes.
        held_out: Every matrix no fit fold holds. Empty for a single-matrix dataset, whose one
            matrix is in every fold and which holds out right-hand sides only.
    """

    fit: Mapping[MatrixId, MatrixDigest]
    held_out: Mapping[MatrixId, MatrixDigest]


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
        fit=named(record.fit_matrix_ids), held_out=named(record.held_out_matrix_ids())
    )


@dataclass(frozen=True, slots=True)
class SharedMember:
    """One matrix a fit dataset lets a fit read and an evaluation dataset holds out.

    Attributes:
        digest: The matrix.
        fit_ids: Its ids in the fit dataset, ascending.
        held_out_ids: Its ids in the evaluation dataset, ascending.
    """

    digest: MatrixDigest
    fit_ids: tuple[MatrixId, ...]
    held_out_ids: tuple[MatrixId, ...]


def shared_members(fit: MatrixMembers, evaluation: MatrixMembers) -> tuple[SharedMember, ...]:
    """Every matrix in the fit folds of ``fit`` that ``evaluation`` holds out, by digest.

    Returns:
        The shared matrices, in the order of their first held-out id; empty when the two are
        disjoint.
    """
    fit_ids = _ids_by_digest(fit.fit)
    held_out_ids = _ids_by_digest(evaluation.held_out)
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
