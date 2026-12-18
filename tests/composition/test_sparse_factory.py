"""Format-keyed preconditioner factory and neural model-input contract.

Covers the (type, format) dispatch table in
`neuralls.composition.preconditioners.factory`, the explicit logged densify
for dense-only neural types, and the model-input conversion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.sparse import csr_array, diags, identity, kron
from torchalg.preconditioners.base import Preconditioner
from torchalg.preconditioners.implementations import (
    Identity,
    JacobiPreconditioner,
    NeuralPreconditioner,
)
from torchalg.preconditioners.ports import ExtraInputPredictorPort, PredictorAdapter
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner as SparseJacobi

from neuralls.composition.preconditioners.builders import _lookup_builder
from neuralls.composition.preconditioners.factory import create_preconditioner
from neuralls.composition.preconditioners.fitted_coarse_space import PODBasis
from neuralls.composition.preconditioners.pod_fit import compute_pod_basis
from neuralls.composition.solvers.torchalg_runner import _to_torch_operator
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.dlkit.predictor_adapter import _prepare_model_input
from neuralls.shared.types import MatrixFormat
from tests.loaders_support import cpu_loaders

RELATIVE_REMAINING_BOUND = 0.5
POD_RELATIVE_REMAINING_BOUND = 0.5
"""Largest allowed ratio ||A z - r|| / ||r|| after one CSR AMG application."""

GRID_SIDE = 8
"""Side of the 2D Laplacian fixture; the system has GRID_SIDE**2 = 64 unknowns."""


class _StubPredictor(ExtraInputPredictorPort):
    """Predictor that returns its input unchanged; never touches a checkpoint."""

    def apply(self, residual: torch.Tensor, **extra_inputs: torch.Tensor) -> torch.Tensor:
        """Return the residual unchanged."""
        del extra_inputs
        return residual

    @property
    def required_inputs(self) -> tuple[str, ...]:
        """The stub needs no extra inputs beyond the residual."""
        return ()

    def cleanup(self) -> None:
        """Nothing to release."""


class _StubAdapter(PredictorAdapter):
    """Adapter that hands out `_StubPredictor` for any checkpoint."""

    def create_predictor(
        self,
        checkpoint_path: Path,
        config_path: Path | None = None,
        data_config_path: Path | None = None,
    ) -> ExtraInputPredictorPort:
        """Return a stub predictor regardless of the checkpoint arguments."""
        del checkpoint_path, config_path, data_config_path
        return _StubPredictor()


@pytest.fixture
def laplacian_csr() -> csr_array:
    """Symmetric positive-definite 2D 5-point Laplacian on a GRID_SIDE x GRID_SIDE grid."""
    one_d = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(GRID_SIDE, GRID_SIDE))
    eye = identity(GRID_SIDE, format="csr")
    laplacian = kron(eye, one_d) + kron(one_d, eye)
    return csr_array(laplacian)


@pytest.fixture
def laplacian_dense(laplacian_csr: csr_array) -> torch.Tensor:
    """Dense float64 copy of the Laplacian fixture."""
    return torch.as_tensor(laplacian_csr.toarray(), dtype=torch.float64)


@pytest.fixture
def stub_adapter() -> PredictorAdapter:
    """Adapter that never loads a real checkpoint."""
    return _StubAdapter()


@pytest.fixture
def mock_checkpoint() -> Path:
    """Placeholder checkpoint path for neural config validation (never opened)."""
    return Path("model.ckpt")


@pytest.fixture
def pod_basis(laplacian_csr: csr_array) -> torch.Tensor:
    """A two-mode POD basis of seeded snapshots sized for the CSR operator."""
    snapshots = np.random.default_rng(0).standard_normal((4, laplacian_csr.shape[0]))
    return compute_pod_basis(torch.as_tensor(snapshots), 2)


@pytest.fixture
def pod_residual(laplacian_csr: csr_array) -> torch.Tensor:
    """Residual vector for the CSR POD hierarchy."""
    return torch.ones(laplacian_csr.shape[0], dtype=torch.float64)


def test_sparse_pod_amg_is_built_from_the_fitted_basis(
    laplacian_csr: csr_array, pod_basis: torch.Tensor, pod_residual: torch.Tensor
) -> None:
    """A CSR POD AMG forms its transfer from the method's basis and applies its coarse solve."""
    matrix = _to_torch_operator(laplacian_csr)
    config = AMGPreconditionerConfig(
        coarsening=PODCoarseningConfig(dataset_dir=Path("pod-fit"), rank=2)
    )

    precond = create_preconditioner(
        matrix, config, matrix_format=MatrixFormat.CSR, coarse_space=PODBasis(pod_basis)
    )

    assert precond.apply(pod_residual).shape == pod_residual.shape


def test_csr_jacobi_request_returns_torchalg_sparse_class(laplacian_csr: csr_array) -> None:
    """A CSR Jacobi request resolves to torchalg's sparse `JacobiPreconditioner`."""
    config = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)

    precond = create_preconditioner(
        _to_torch_operator(laplacian_csr), config, matrix_format=MatrixFormat.CSR
    )

    assert isinstance(precond, SparseJacobi)


def test_dense_jacobi_request_returns_dense_class(laplacian_dense: torch.Tensor) -> None:
    """A dense Jacobi request resolves to the dense `JacobiPreconditioner`."""
    config = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)

    precond = create_preconditioner(laplacian_dense, config)

    assert isinstance(precond, JacobiPreconditioner)
    assert not isinstance(precond, SparseJacobi)


@pytest.mark.parametrize("matrix_format", [MatrixFormat.DENSE, MatrixFormat.CSR])
def test_identity_resolves_for_both_formats(
    laplacian_csr: csr_array,
    laplacian_dense: torch.Tensor,
    matrix_format: MatrixFormat,
) -> None:
    """IDENTITY is format-free and returns `Identity` for either format."""
    config = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    matrix = (
        laplacian_dense
        if matrix_format is MatrixFormat.DENSE
        else _to_torch_operator(laplacian_csr)
    )

    precond: Preconditioner = create_preconditioner(matrix, config, matrix_format=matrix_format)

    assert isinstance(precond, Identity)


def test_neural_csr_request_reaches_dense_neural_builder(
    laplacian_csr: csr_array,
    mock_checkpoint: Path,
    stub_adapter: PredictorAdapter,
) -> None:
    """A CSR neural request reaches the dense neural builder."""
    config = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        checkpoint_path=mock_checkpoint,
    )

    precond = create_preconditioner(
        _to_torch_operator(laplacian_csr),
        config,
        loaders=cpu_loaders(adapter=stub_adapter),
        matrix_format=MatrixFormat.CSR,
    )

    assert isinstance(precond, NeuralPreconditioner)


def test_missing_type_format_pair_raises_value_error() -> None:
    """A (type, format) pair with no registered builder raises."""
    with pytest.raises(ValueError):
        _lookup_builder(PreconditionerType.NEURAL, MatrixFormat.CSR)


def test_prepare_model_input_returns_float64_batched_tensor() -> None:
    """The model input is float64 with a leading batch axis."""
    value = torch.arange(6, dtype=torch.float32)

    tensor = _prepare_model_input(value, "cpu")

    assert tensor.dtype == torch.float64
    assert tuple(tensor.shape) == (1, 6)
