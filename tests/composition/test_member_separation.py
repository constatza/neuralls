"""A method fitted on one dataset is refused when another dataset holds its fit matrices out."""

from __future__ import annotations

from collections.abc import Mapping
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
from neuralls.platform.config.models.coarsening import (
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.storage.trained_model import TrainedModelFiles
from neuralls.shared.digest import Digest
from neuralls.shared.types import AssignmentId, DatasetId, MatrixId, PreconditionerName

type Method = tuple[PreconditionerConfig, MethodDataSource]

FIT, EVALUATION, SINGLE, TRAINING = (
    Path("data") / name for name in ("fit", "evaluation", "single", "training")
)
NET = AssignmentId("net")
SPLIT = Digest("sha256:" + "0" * 64)
A, B, C = (MatrixDigest(letter * 64) for letter in "abc")


def _trained_on(dataset_dir: Path) -> Checkpoints:
    files = TrainedModelFiles(Path("model.ckpt"), Path("fit.toml"))
    stage = ExperimentStage(CaseConfigKey("case", "config"), TRAIN, "net")
    return Checkpoints((TrainedModel(NET, files, dataset_dir, stage),))


JACOBI: Method = (StandardPreconditionerConfig(type=PreconditionerType.JACOBI), NoFitData())
INLINE: Method = (
    AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=FIT)),
    InlineFit(PODCoarseningConfig(dataset_dir=FIT)),
)
TRAINED: Method = (JACOBI[0], _trained_on(FIT))
PREDICTED: Method = (
    AMGPreconditionerConfig(
        coarsening=NeuralPODCoarseningConfig(dataset_dir=FIT, assignment=NET, input_names=("x",))
    ),
    _trained_on(TRAINING),
)
"""A POD basis of what a network trained on ``TRAINING`` predicts from the parameters of ``FIT``."""


@pytest.fixture
def members() -> Mapping[Path, MatrixMembers]:
    """``EVALUATION`` holds out matrix B, which a fit of ``FIT`` reads; no other pair shares one."""
    return {
        FIT: MatrixMembers(SPLIT, {MatrixId(0): A, MatrixId(1): B}, {MatrixId(2): C}),
        EVALUATION: MatrixMembers(SPLIT, {}, {MatrixId(40): B, MatrixId(41): C}),
        SINGLE: MatrixMembers(SPLIT, {MatrixId(7): A}, {}),
        TRAINING: MatrixMembers(SPLIT, {MatrixId(0): A}, {}),
    }


@pytest.fixture
def reader(members: Mapping[Path, MatrixMembers]) -> MembersReader:
    return members.__getitem__


@pytest.mark.parametrize(
    "method", [INLINE, TRAINED, PREDICTED], ids=["inline-fit", "trained", "predicted-snapshots"]
)
def test_a_fit_on_a_held_out_matrix_of_another_dataset_is_refused(
    method: Method, reader: MembersReader
) -> None:
    with pytest.raises(FitOnHeldOutMembersError) as raised:
        require_disjoint_members(*method, (EVALUATION,), reader)

    error = raised.value
    assert (error.method, error.fit_dataset, error.evaluation_dataset, error.shared) == (
        PreconditionerName(method[0].name),
        DatasetId("fit"),
        DatasetId("evaluation"),
        (SharedMember(B, fit_ids=(MatrixId(1),), held_out_ids=(MatrixId(40),)),),
    )


@pytest.mark.parametrize(
    ("fitted_on", "evaluation"),
    [(TRAINING, EVALUATION), (FIT, SINGLE)],
    ids=["disjoint", "single-matrix-in-sample"],
)
def test_disjoint_datasets_and_single_matrix_in_sample_evaluation_pass(
    fitted_on: Path, evaluation: Path, reader: MembersReader
) -> None:
    """The single-matrix dataset holds its one matrix, which the fit read, in no held-out fold."""
    require_disjoint_members(JACOBI[0], _trained_on(fitted_on), (evaluation,), reader)


@pytest.mark.parametrize(
    ("methods", "evaluations", "expected"),
    [
        ((INLINE,), (FIT,), ()),
        ((JACOBI,), (EVALUATION,), ()),
        ((JACOBI, INLINE, TRAINED), (FIT, EVALUATION, SINGLE), (FIT, EVALUATION, SINGLE)),
        ((PREDICTED,), (FIT, EVALUATION), (TRAINING, FIT, EVALUATION)),
    ],
    ids=["own-dataset", "no-fit-data", "each-other-dataset", "predicted-snapshots"],
)
def test_the_declared_datasets_are_each_side_of_every_checked_pair(
    methods: tuple[Method, ...], evaluations: tuple[Path, ...], expected: tuple[Path, ...]
) -> None:
    """None where the dataset's own split separates, or nothing is fitted."""
    assert member_dataset_dirs(methods, evaluations) == expected
