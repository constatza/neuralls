"""`PreconditionerService` builds the implementation matching the matrix's layout."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from dlkit.infrastructure.types.split import IndexSplit
from torchalg.sparse.preconditioners.jacobi import (
    JacobiPreconditioner as SparseJacobiPreconditioner,
)

from neuralls.composition.comparison import _preconditioner_setup
from neuralls.composition.comparison._preconditioner_setup import PreconditionerService
from neuralls.composition.preconditioners.fitted_coarse_space import FittedCoarseSpace, PODBasis
from neuralls.platform.config.models.coarsening import (
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.types import AssignmentId
from tests.fakes.fit_data import FakeFitData
from tests.fakes.split_store import InMemorySplitStore

FIT_DIR = Path("pod-fit")


@pytest.fixture
def diagonal_matrix() -> torch.Tensor:
    """Well-conditioned 4x4 SPD diagonal matrix."""
    return torch.diag(torch.tensor([4.0, 3.0, 2.0, 2.0], dtype=torch.float64))


@pytest.fixture
def service() -> PreconditionerService:
    return PreconditionerService(FakeFitData(), InMemorySplitStore())


@pytest.fixture
def parameters() -> np.ndarray:
    """One parameter row per dataset row."""
    return np.arange(10.0).reshape(5, 2)


@pytest.fixture
def splits() -> InMemorySplitStore:
    """The fit dataset's rows 1, 2 and 4 are its train fold."""
    return InMemorySplitStore(
        {FIT_DIR: IndexSplit(train=(1, 2, 4), validation=(0,), test=(3,), predict=None)}
    )


@pytest.mark.parametrize(
    ("to_layout", "expected"),
    [
        (torch.Tensor.to_sparse_csr, SparseJacobiPreconditioner),
    ],
    ids=["csr"],
)
def test_service_builds_the_implementation_of_the_matrix_layout(
    to_layout: Callable[[torch.Tensor], torch.Tensor],
    expected: type,
    diagonal_matrix: torch.Tensor,
    service: PreconditionerService,
) -> None:
    config = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)

    precond = service.create_preconditioner(to_layout(diagonal_matrix), config)

    assert type(precond) is expected


def test_every_build_of_a_pod_method_borrows_its_fitted_basis(
    monkeypatch: pytest.MonkeyPatch, diagonal_matrix: torch.Tensor
) -> None:
    """The basis is fitted once per method; a build only forms its transfer from it."""
    handed: list[FittedCoarseSpace] = []

    def capture(*_args: object, coarse_space: FittedCoarseSpace, **_kw: object) -> None:
        handed.append(coarse_space)

    monkeypatch.setattr(_preconditioner_setup, "create_preconditioner", capture)
    config = AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=FIT_DIR))
    basis = PODBasis(torch.eye(4, 2, dtype=torch.float64))
    service = PreconditionerService(FakeFitData(), InMemorySplitStore(), coarse_space=basis)

    for _ in range(2):
        service.preload(diagonal_matrix, config)
        service.create_preconditioner(diagonal_matrix, config)

    assert [given is basis for given in handed] == [True, True]


@pytest.mark.parametrize(("n_snapshots", "rows"), [(-1, (1, 2, 4)), (2, (1, 2))])
def test_a_learned_pod_basis_is_predicted_from_the_train_fold_only(
    monkeypatch: pytest.MonkeyPatch,
    diagonal_matrix: torch.Tensor,
    parameters: np.ndarray,
    splits: InMemorySplitStore,
    n_snapshots: int,
    rows: tuple[int, ...],
) -> None:
    """Comparisons draw held-out systems from the test fold, so no prediction covers them."""
    handed: list[tuple[np.ndarray, ...]] = []

    def capture(*_args: object, staged_fit_data: tuple[np.ndarray, ...], **_kw: object) -> None:
        handed.append(staged_fit_data)

    monkeypatch.setattr(_preconditioner_setup, "create_preconditioner", capture)
    config = AMGPreconditionerConfig(
        coarsening=NeuralPODCoarseningConfig(
            dataset_dir=FIT_DIR,
            assignment=AssignmentId("net"),
            input_names=("x",),
            rank=2,
            n_snapshots=n_snapshots,
        )
    )
    service = PreconditionerService(FakeFitData(params=(parameters,)), splits)

    service.preload(diagonal_matrix, config)
    service.create_preconditioner(diagonal_matrix, config)

    ((staged,),) = handed
    np.testing.assert_array_equal(staged, parameters[list(rows)])
