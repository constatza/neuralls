"""A learned local prolongator is fitted once on the train-fold matrices, measured, then built.

The family is a 2-D five-point Poisson operator under four diffusion coefficients: three
bind train rows and are the construction members, the fourth binds the held-out row only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from dlkit.infrastructure.types.split import IndexSplit
from pydantic import ValidationError
from scipy.sparse import csr_array
from torchalg.preconditioners.implementations.pod import LocalProlongatorFit

from neuralls.composition.comparison import _method_fit
from neuralls.composition.comparison._method_fit import (
    FittedLocalSA,
    MethodFitFailed,
    fit_method,
    fitted_coarse_space,
)
from neuralls.composition.preconditioners.coarsening import CsrOnlyCoarseningError
from neuralls.composition.preconditioners.descriptions import describe_realized_preconditioner
from neuralls.composition.preconditioners.factory import create_preconditioner
from neuralls.composition.preconditioners.fitted_coarse_space import (
    NO_FITTED_COARSE_SPACE,
    FittedCoarseSpace,
    FittedCoarseSpaceMismatchError,
    PODBasis,
)
from neuralls.domain.solver.models.cost import MeasuredFit
from neuralls.platform.config.models.coarsening import LocalPODSACoarseningConfig
from neuralls.platform.config.models.preconditioner import AMGPreconditionerConfig
from neuralls.platform.sparse_io.components import to_components
from neuralls.platform.sparse_io.torch_convert import to_torch_csr
from neuralls.shared.scientific_description.catalog import COARSE_DIMENSION
from neuralls.shared.timing import TimingRepeatPolicy
from neuralls.shared.types import CostProvenance, MatrixFormat
from tests.fakes.fit_data import FakeFitData
from tests.fakes.split_store import InMemorySplitStore

CPU = torch.device("cpu")
POLICY = TimingRepeatPolicy(warmup=1, repeats=2)
FAMILY_DIR = Path("poisson-family")
GRID = 12
N_DOFS = GRID * GRID
COEFFICIENTS = (1.0, 1.5, 2.0, 2.5)
HELD_OUT = 3
"""Matrix id bound only to the test row."""
SNAPSHOTS = 8


def _poisson(coefficient: float) -> csr_array:
    line = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(GRID, GRID))
    return csr_array(sp.kronsum(line, line) * coefficient + sp.eye(N_DOFS) * 1e-3)


def _local(ritz_per_member: int, *, smoother_omega: float | None = None) -> AMGPreconditionerConfig:
    return AMGPreconditionerConfig(
        n_levels=2,
        smoother_omega=smoother_omega,
        coarsening=LocalPODSACoarseningConfig(
            dataset_dir=FAMILY_DIR,
            ritz_per_member=ritz_per_member,
            eta=0.3,
            theta=0.08,
            snapshots_per_member=SNAPSHOTS,
            cg_steps=5,
            seed=0,
        ),
    )


@pytest.fixture(scope="module")
def fit_data() -> FakeFitData:
    return FakeFitData(
        matrix_index=np.arange(len(COEFFICIENTS)),
        matrices={i: _poisson(coefficient) for i, coefficient in enumerate(COEFFICIENTS)},
    )


@pytest.fixture(scope="module")
def splits() -> InMemorySplitStore:
    return InMemorySplitStore(
        {FAMILY_DIR: IndexSplit(train=(0, 1, 2), validation=(), test=(HELD_OUT,), predict=None)}
    )


@pytest.fixture(scope="module")
def local_fit(fit_data: FakeFitData, splits: InMemorySplitStore) -> FittedLocalSA:
    fit = fit_method(_local(2), fit_data=fit_data, splits=splits, device=CPU, policy=POLICY)
    assert isinstance(fit, FittedLocalSA)
    return fit


@pytest.fixture
def held_out(fit_data: FakeFitData) -> torch.Tensor:
    return to_torch_csr(to_components(fit_data.matrices[HELD_OUT]))


def _refuse_fit(*args: object, **kwargs: object) -> LocalProlongatorFit:
    del args, kwargs
    raise ValueError("refused")


@pytest.mark.parametrize("fails", [False, True], ids=["fitted", "a-refused-fit-fails"])
def test_a_local_fit_reads_only_train_matrices_and_is_measured_whether_it_succeeds_or_fails(
    fit_data: FakeFitData,
    splits: InMemorySplitStore,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    """The held-out member is never read; a failure inside the timed fit keeps its cost."""
    if fails:
        monkeypatch.setattr(_method_fit, "fit_local_prolongator", _refuse_fit)
    fit_data.matrix_reads.clear()

    fit = fit_method(_local(2), fit_data=fit_data, splits=splits, device=CPU, policy=POLICY)

    assert set(fit_data.matrix_reads) == {0, 1, 2}
    match fit:
        case FittedLocalSA(cost=cost) if not fails:
            assert len(cost.samples_seconds) == POLICY.repeats
        case MethodFitFailed(error=ValueError(), cost=MeasuredFit() as cost) if fails:
            pass
        case _:
            pytest.fail(f"unexpected outcome {fit!r}")
    assert cost.cost.provenance is CostProvenance.MEASURED


def test_a_held_out_csr_build_uses_the_fit_and_reports_its_realized_coarse_dimension(
    local_fit: FittedLocalSA, held_out: torch.Tensor
) -> None:
    precond = create_preconditioner(
        held_out,
        _local(2),
        matrix_format=MatrixFormat.CSR,
        coarse_space=fitted_coarse_space(local_fit),
    )

    assert precond.apply(torch.ones(N_DOFS, dtype=torch.float64)).shape == (N_DOFS,)
    ((key, coarse),) = [
        (fact.key, fact.value) for fact in describe_realized_preconditioner(precond)
    ]
    assert key == COARSE_DIMENSION
    match coarse:
        case int() as dimension:
            assert 0 < dimension < N_DOFS
        case _:
            pytest.fail(f"coarse dimension is not a count: {coarse!r}")


@pytest.mark.parametrize(
    ("matrix_format", "space", "error"),
    [
        (MatrixFormat.DENSE, "fit", CsrOnlyCoarseningError),
        (MatrixFormat.CSR, "none", FittedCoarseSpaceMismatchError),
        (MatrixFormat.CSR, "pod", FittedCoarseSpaceMismatchError),
    ],
    ids=["dense-matrix", "no-fit", "a-pod-basis"],
)
def test_a_local_build_is_refused_on_a_dense_matrix_or_without_its_fit(
    local_fit: FittedLocalSA,
    held_out: torch.Tensor,
    matrix_format: MatrixFormat,
    space: str,
    error: type[Exception],
) -> None:
    spaces: dict[str, FittedCoarseSpace] = {
        "fit": local_fit.fit,
        "none": NO_FITTED_COARSE_SPACE,
        "pod": PODBasis(torch.zeros(N_DOFS, 1, dtype=torch.float64)),
    }
    matrix = held_out.to_dense() if matrix_format is MatrixFormat.DENSE else held_out

    with pytest.raises(error) as refused:
        create_preconditioner(
            matrix, _local(2), matrix_format=matrix_format, coarse_space=spaces[space]
        )

    match refused.value:
        case CsrOnlyCoarseningError(method=method):
            assert method == "local_pod_sa"
        case FittedCoarseSpaceMismatchError(expected=expected, dataset_dir=dataset_dir):
            assert (expected, dataset_dir) == (LocalProlongatorFit, FAMILY_DIR)


@pytest.mark.parametrize(
    ("ritz_per_member", "smoother_omega"),
    [(2, 0.67), (SNAPSHOTS + 1, None)],
    ids=["a-smoother-damping", "more-ritz-vectors-than-snapshots"],
)
def test_a_local_method_is_refused_at_load(
    ritz_per_member: int, smoother_omega: float | None
) -> None:
    """The preset fixes the Jacobi damping, and a member's span has at most its snapshots."""
    with pytest.raises(ValidationError):
        _local(ritz_per_member, smoother_omega=smoother_omega)
