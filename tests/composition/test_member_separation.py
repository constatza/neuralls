"""A method fitted on one dataset is refused when another dataset holds its fit matrices out."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from neuralls.composition.comparison.member_separation import (
    FitOnHeldOutMembersError,
    MembersReader,
    member_dataset_dirs,
    require_disjoint_members,
)
from neuralls.composition.comparison.method_data_origin import (
    Checkpoints,
    InlineFit,
    MethodDataSource,
    NoFitData,
    TrainedModel,
)
from neuralls.composition.stale_output import ExperimentStage
from neuralls.domain.matrix_identity import MatrixDigest
from neuralls.domain.pipeline.operation import TRAIN
from neuralls.domain.solver.models.matrix_members import MatrixMembers, SharedMember
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.storage.trained_model import TrainedModelFiles
from neuralls.shared.types import AssignmentId, DatasetId, MatrixId, PreconditionerName

METHOD = PreconditionerName("pod")
FIT, EVALUATION, SINGLE = Path("data/fit"), Path("data/evaluation"), Path("data/single")
A, B, C = (MatrixDigest(letter * 64) for letter in "abc")

INLINE = InlineFit(PODCoarseningConfig(dataset_dir=FIT))
TRAINED = Checkpoints(
    (
        TrainedModel(
            AssignmentId("net"),
            TrainedModelFiles(Path("model.ckpt"), Path("fit.toml")),
            FIT,
            ExperimentStage(CaseConfigKey("case", "config"), TRAIN, "net"),
        ),
    )
)


@pytest.fixture
def reader() -> Callable[[Mapping[Path, MatrixMembers]], MembersReader]:
    """A members reader over in-memory datasets; reading any other dataset is a `KeyError`."""

    def _reader(members: Mapping[Path, MatrixMembers]) -> MembersReader:
        return members.__getitem__

    return _reader


@pytest.mark.parametrize("source", [INLINE, TRAINED], ids=["inline-fit", "trained"])
def test_a_fit_on_a_held_out_matrix_of_another_dataset_is_refused(
    source: MethodDataSource, reader: Callable[[Mapping[Path, MatrixMembers]], MembersReader]
) -> None:
    members = {
        FIT: MatrixMembers(fit={MatrixId(0): A, MatrixId(1): B}, held_out={MatrixId(2): C}),
        EVALUATION: MatrixMembers(fit={}, held_out={MatrixId(40): B, MatrixId(41): C}),
    }

    with pytest.raises(FitOnHeldOutMembersError) as raised:
        require_disjoint_members(METHOD, source, (EVALUATION,), reader(members))

    error = raised.value
    assert (error.method, error.fit_dataset, error.evaluation_dataset, error.shared) == (
        METHOD,
        DatasetId("fit"),
        DatasetId("evaluation"),
        (SharedMember(B, fit_ids=(MatrixId(1),), held_out_ids=(MatrixId(40),)),),
    )


def test_disjoint_datasets_and_single_matrix_in_sample_evaluation_pass(
    reader: Callable[[Mapping[Path, MatrixMembers]], MembersReader],
) -> None:
    """The single-matrix dataset holds its one matrix, which the fit read, in no held-out fold."""
    members = {
        FIT: MatrixMembers(fit={MatrixId(0): A}, held_out={MatrixId(1): B}),
        EVALUATION: MatrixMembers(fit={MatrixId(0): B}, held_out={MatrixId(1): C}),
        SINGLE: MatrixMembers(fit={MatrixId(7): A}, held_out={}),
    }

    require_disjoint_members(METHOD, INLINE, (EVALUATION, SINGLE), reader(members))


@pytest.mark.parametrize(
    ("source", "evaluation"),
    [(INLINE, FIT), (NoFitData(), EVALUATION)],
    ids=["own-dataset", "no-fit-data"],
)
def test_nothing_is_read_where_the_datasets_own_split_separates_or_nothing_is_fitted(
    source: MethodDataSource,
    evaluation: Path,
    reader: Callable[[Mapping[Path, MatrixMembers]], MembersReader],
) -> None:
    require_disjoint_members(METHOD, source, (evaluation,), reader({}))

    assert member_dataset_dirs((source,), (evaluation,)) == ()


def test_the_declared_datasets_are_each_side_of_every_checked_pair() -> None:
    assert member_dataset_dirs((NoFitData(), INLINE, TRAINED), (FIT, EVALUATION, SINGLE)) == (
        FIT,
        EVALUATION,
        SINGLE,
    )
