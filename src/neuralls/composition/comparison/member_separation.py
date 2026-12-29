"""Refuse a method fitted on a matrix it is evaluated on, when the two lie in different datasets.

A dataset's pinned split keeps each of its matrices in one fold, so a method fitted and
evaluated on one dataset never sees a held-out matrix. A method fitted on dataset F and
evaluated on dataset E has no such split between the two: each has its own, and their matrix
ids do not compare. The members file each build writes (`platform/storage/matrix_members.py`)
names the matrices of each side by content, and the one rule here reads it: no matrix a fit of
F can read may be one E holds out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import assert_never

from neuralls.composition.comparison.method_data_origin import (
    Checkpoints,
    InlineFit,
    MethodDataSource,
    NoFitData,
)
from neuralls.domain.solver.models.matrix_members import (
    MatrixMembers,
    SharedMember,
    shared_members,
)
from neuralls.platform.storage.manifest import dataset_id_of
from neuralls.shared.types import DatasetId, PreconditionerName

type MembersReader = Callable[[Path], MatrixMembers]
"""Reads the members a dataset directory's last build recorded."""


class FitOnHeldOutMembersError(ValueError):
    """A method fitted on matrices that the dataset it is evaluated on holds out.

    Attributes:
        method: The method.
        fit_dataset: The dataset it is fitted or trained on.
        evaluation_dataset: The dataset whose held-out matrices it is evaluated on.
        shared: Each matrix in both, with its ids in either dataset.
    """

    def __init__(
        self,
        method: PreconditionerName,
        fit_dataset: DatasetId,
        evaluation_dataset: DatasetId,
        shared: tuple[SharedMember, ...],
    ) -> None:
        self.method = method
        self.fit_dataset = fit_dataset
        self.evaluation_dataset = evaluation_dataset
        self.shared = shared
        first = shared[0]
        super().__init__(
            f"Method '{method}' is fitted on dataset '{fit_dataset}' and evaluated on "
            f"'{evaluation_dataset}', which holds out {len(shared)} of the matrices the fit "
            f"reads: for example matrix {list(first.held_out_ids)} of '{evaluation_dataset}' is "
            f"matrix {list(first.fit_ids)} of '{fit_dataset}'. Fit on a dataset built only "
            "from matrices the evaluation does not hold out."
        )


def fit_dataset_dirs_of(source: MethodDataSource) -> tuple[Path, ...]:
    """Every dataset ``source`` is fitted or trained on, each once; none for a method that is not."""
    match source:
        case NoFitData():
            return ()
        case InlineFit() as fitted:
            return (fitted.fit_dataset,)
        case Checkpoints(models=models):
            return tuple(dict.fromkeys(model.dataset_dir for model in models))
        case unreachable:
            assert_never(unreachable)


def _checked_pairs(
    source: MethodDataSource, evaluation_dirs: Iterable[Path]
) -> tuple[tuple[Path, Path], ...]:
    """Each (fit dataset, evaluation dataset) pair of two different datasets."""
    fitted_on = fit_dataset_dirs_of(source)
    return tuple(
        (fit_dir, evaluation_dir)
        for evaluation_dir in dict.fromkeys(evaluation_dirs)
        for fit_dir in fitted_on
        if fit_dir != evaluation_dir
    )


def member_dataset_dirs(
    sources: Iterable[MethodDataSource], evaluation_dirs: Iterable[Path]
) -> tuple[Path, ...]:
    """Every dataset whose members file `require_disjoint_members` reads for ``sources``.

    What a stage declares as its inputs, so the files read and the files declared follow from
    one rule. Empty when no method is fitted on another dataset than it is evaluated on.
    """
    evaluated = tuple(dict.fromkeys(evaluation_dirs))
    return tuple(
        dict.fromkeys(
            directory
            for source in sources
            for pair in _checked_pairs(source, evaluated)
            for directory in pair
        )
    )


def require_disjoint_members(
    method: PreconditionerName,
    source: MethodDataSource,
    evaluation_dirs: Iterable[Path],
    read_members: MembersReader,
) -> None:
    """Fail if ``method`` is fitted on a matrix one of ``evaluation_dirs`` holds out.

    Checked for every dataset F the method is fitted or trained on and every other dataset E it
    is evaluated on: the fit members of F, the matrices of its train and validation folds, must
    share no digest with the held-out members of E. Both folds count whichever the fit reads,
    so a refusal never depends on that choice.

    Where F is E nothing is read: that dataset's own pinned split keeps every matrix in one
    fold, so its fit and held-out members are disjoint by construction. A single-matrix
    dataset holds out right-hand sides only, has no held-out member and so is never refused:
    evaluating on the matrix a method was fitted on is then the declared, in-sample design.

    Args:
        method: The method, named in the error.
        source: What the method is built from.
        evaluation_dirs: The datasets its systems are drawn from.
        read_members: Reads a dataset directory's members.

    Raises:
        FitOnHeldOutMembersError: Naming the first pair of datasets that share a matrix.
        Every error of ``read_members``.
    """
    for fit_dir, evaluation_dir in _checked_pairs(source, evaluation_dirs):
        shared = shared_members(read_members(fit_dir), read_members(evaluation_dir))
        if shared:
            raise FitOnHeldOutMembersError(
                method, dataset_id_of(fit_dir), dataset_id_of(evaluation_dir), shared
            )
