"""Unit tests for preconditioner factory function.

Tests factory creation, error handling, and edge cases independent of solver internals.
Follows project principles:
- Use fixtures for all test data
- No file IO: checkpoints are locations only the mock adapters see
- Type hints throughout
- Focus on our own logic, not torchalg internals
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.testing import assert_close
from torchalg.preconditioners.base import PreconditionerContext
from torchalg.preconditioners.implementations import (
    ILUPreconditioner,
    JacobiPreconditioner,
)
from torchalg.preconditioners.implementations.amg import (
    AdaptiveSAPreconditioner,
    AMGPreconditioner,
    BootstrapAMGPreconditioner,
)
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy

from neuralls.composition.preconditioners import builders
from neuralls.composition.preconditioners import coarsening as coarsening_builders
from neuralls.composition.preconditioners.factory import create_preconditioner
from neuralls.composition.preconditioners.fitted_coarse_space import PODBasis
from neuralls.composition.preconditioners.schedule import (
    PreconditionerScheduleConfig,
    create_scheduled_preconditioner,
)
from neuralls.platform.config.models.coarsening import (
    AggregationCoarseningConfig,
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
    TargetDimCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AdaptiveSAPreconditionerConfig,
    AMGPreconditionerConfig,
    BootstrapAMGPreconditionerConfig,
    ConcretePreconditionerConfig,
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.types import MatrixFormat
from tests.fakes.inference_predictor import full_rank_predictor_factory
from tests.fakes.predictor import RecordingAdapter
from tests.loaders_support import MOCK_ASSIGNMENT, MOCK_TRAINED, cpu_loaders

HALF = 0.5
"""Scale of the fake predictor, so its output differs from the identity's."""

# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def well_conditioned_matrix() -> torch.Tensor:
    """Well-conditioned 4x4 SPD matrix for testing (condition number ~2)."""
    return torch.diag(torch.tensor([4.0, 3.0, 2.0, 2.0], dtype=torch.float64))


@pytest.fixture
def dense_spd_matrix() -> torch.Tensor:
    """Dense 5x5 SPD tridiagonal matrix for ILU testing."""
    n = 5
    return (
        2 * torch.eye(n, dtype=torch.float64)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), 1)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), -1)
    )


@pytest.fixture
def dense_spd_matrix_20() -> torch.Tensor:
    """Dense 20x20 SPD tridiagonal matrix, large enough for Bootstrap AMG to coarsen."""
    n = 20
    return (
        2 * torch.eye(n, dtype=torch.float64)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), 1)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), -1)
    )


@pytest.fixture
def residual_vector() -> torch.Tensor:
    """4D residual vector."""
    return torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)


FIT_DIR = Path("pod-fit")


@pytest.fixture
def pod_basis(well_conditioned_matrix: torch.Tensor) -> torch.Tensor:
    """An orthonormal two-mode basis of the 4x4 system, as its method fitted it."""
    n = well_conditioned_matrix.shape[0]
    return torch.linalg.qr(torch.randn(n, 2, generator=torch.Generator().manual_seed(0)))[0].to(
        torch.float64
    )


@pytest.fixture
def parameter_arrays() -> tuple[np.ndarray, ...]:
    """One in-memory `params` array of four samples with two columns."""
    return (np.random.default_rng(0).standard_normal((4, 2)),)


# ==============================================================================
# Factory Tests - Neural
# ==============================================================================


def test_neural_preconditioner_with_custom_adapter(
    well_conditioned_matrix: torch.Tensor, residual_vector: torch.Tensor
) -> None:
    """NeuralPreconditioner delegates to the injected adapter's predictor (DIP)."""
    mock_adapter = RecordingAdapter(scale=HALF)

    config = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        assignment=MOCK_ASSIGNMENT,
    )

    precond = create_preconditioner(
        well_conditioned_matrix,
        config,
        loaders=cpu_loaders(adapter=mock_adapter),
        trained=MOCK_TRAINED,
    )
    result = precond.apply(residual_vector)

    expected = residual_vector * HALF
    assert_close(result, expected)


# ==============================================================================
# Factory Tests - AMG
# ==============================================================================


def test_factory_creates_amg_preconditioner_with_pod_coarsening(
    well_conditioned_matrix: torch.Tensor, pod_basis: torch.Tensor
) -> None:
    """The build only forms the transfer from the basis its method fitted beforehand."""
    config = AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=FIT_DIR, rank=2))

    precond = create_preconditioner(
        well_conditioned_matrix, config, coarse_space=PODBasis(pod_basis)
    )

    assert isinstance(precond, AMGPreconditioner)
    assert isinstance(precond._coarsening, PODCoarseningStrategy)
    assert precond._coarsening.rank == 2


def test_factory_creates_amg_preconditioner_with_neural_pod_coarsening(
    well_conditioned_matrix: torch.Tensor,
    residual_vector: torch.Tensor,
    parameter_arrays: tuple[np.ndarray, ...],
) -> None:
    """Factory creates AMGPreconditioner for AMG type with neural POD coarsening.

    The snapshot ensemble is predicted by a checkpoint (via the injected
    `inference_predictor_factory`), not read from a precomputed solutions
    array — the gap this task closes.
    """
    coarsening = NeuralPODCoarseningConfig(
        dataset_dir=FIT_DIR,
        assignment=MOCK_ASSIGNMENT,
        input_names=("x",),
        rank=2,
    )
    config = AMGPreconditionerConfig(coarsening=coarsening)
    factory = full_rank_predictor_factory(output_dim=well_conditioned_matrix.shape[0])

    precond = create_preconditioner(
        well_conditioned_matrix,
        config,
        loaders=cpu_loaders(factory=factory),
        trained=MOCK_TRAINED,
        staged_fit_data=parameter_arrays,
    )

    assert isinstance(precond, AMGPreconditioner)
    result = precond.apply(residual_vector)
    assert result.shape == residual_vector.shape


def test_factory_builds_the_preconditioner_each_config_names(
    dense_spd_matrix: torch.Tensor, dense_spd_matrix_20: torch.Tensor
) -> None:
    """Each config builds its own torchalg preconditioner."""
    configs = (
        StandardPreconditionerConfig(type=PreconditionerType.ILU),
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.05, omega=0.5)),
        AMGPreconditionerConfig(
            coarsening=TargetDimCoarseningConfig(
                target_coarse_dim=2, theta_min=0.1, theta_max=0.9, step=0.1, omega=0.5
            )
        ),
        AdaptiveSAPreconditionerConfig(max_coarse=1, num_candidates=3, theta=0.1),
        BootstrapAMGPreconditionerConfig(max_coarse=5, seed=0),
    )
    built = [
        type(create_preconditioner(matrix, config))
        for matrix, config in zip(
            (dense_spd_matrix,) * 4 + (dense_spd_matrix_20,), configs, strict=True
        )
    ]
    assert built == [
        ILUPreconditioner,
        AMGPreconditioner,
        AMGPreconditioner,
        AdaptiveSAPreconditioner,
        BootstrapAMGPreconditioner,
    ]


_AGGREGATION = {"theta": 0.03, "omega": 0.6}
_TARGET_DIM = {
    "target_coarse_dim": 4,
    "theta_min": 0.1,
    "theta_max": 0.9,
    "step": 0.2,
    "omega": 0.6,
}
_ADAPTIVE_SA = {
    "num_candidates": 2,
    "candidate_iters": 7,
    "max_coarse": 5,
    "theta": 0.03,
    "omega": 0.6,
    "seed": 11,
    "n_pre": 4,
    "n_post": 6,
}
_BOOTSTRAP = {
    "k_r": 9,
    "eta": 6,
    "n_bootstrap_cycles": 2,
    "nu": 7,
    "delta": 0.65,
    "theta_ad": 0.35,
    "caliber": 3,
    "gamma": 1.4,
    "use_lsr": False,
    "max_coarse": 5,
    "seed": 11,
}
_CYCLE = {"smoother_omega": 0.55, "pre_smoothing_steps": 4, "post_smoothing_steps": 6}
_LEVELS = 3


@pytest.mark.parametrize(
    ("module", "constructor", "matrix_format", "config", "expected"),
    [
        pytest.param(
            coarsening_builders,
            "AggregationCoarsening",
            MatrixFormat.DENSE,
            AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(**_AGGREGATION)),
            _AGGREGATION,
            id="aggregation-dense",
        ),
        pytest.param(
            builders,
            "sparse_vcycle_amg",
            MatrixFormat.CSR,
            AMGPreconditionerConfig(
                coarsening=AggregationCoarseningConfig(**_AGGREGATION), n_levels=_LEVELS, **_CYCLE
            ),
            _AGGREGATION | {"n_levels": _LEVELS, "smoother_omega": 0.55, "n_pre": 4, "n_post": 6},
            id="aggregation-csr",
        ),
        pytest.param(
            coarsening_builders,
            "TargetDimensionCoarsening",
            MatrixFormat.DENSE,
            AMGPreconditionerConfig(coarsening=TargetDimCoarseningConfig(**_TARGET_DIM)),
            _TARGET_DIM | {"cache_candidates": True},
            id="target-dim",
        ),
        *(
            pytest.param(
                builders,
                constructor,
                matrix_format,
                config(n_levels=_LEVELS, **fields),
                fields | {"max_levels": _LEVELS},
                id=constructor,
            )
            for constructor, matrix_format, config, fields in (
                (
                    "AdaptiveSAPreconditioner",
                    MatrixFormat.DENSE,
                    AdaptiveSAPreconditionerConfig,
                    _ADAPTIVE_SA,
                ),
                (
                    "SparseAdaptiveSAPreconditioner",
                    MatrixFormat.CSR,
                    AdaptiveSAPreconditionerConfig,
                    _ADAPTIVE_SA,
                ),
                (
                    "BootstrapAMGPreconditioner",
                    MatrixFormat.DENSE,
                    BootstrapAMGPreconditionerConfig,
                    _BOOTSTRAP,
                ),
                (
                    "SparseBootstrapAMGPreconditioner",
                    MatrixFormat.CSR,
                    BootstrapAMGPreconditionerConfig,
                    _BOOTSTRAP,
                ),
            )
        ),
    ],
)
def test_every_amg_field_reaches_torchalg(
    monkeypatch: pytest.MonkeyPatch,
    dense_spd_matrix_20: torch.Tensor,
    module: ModuleType,
    constructor: str,
    matrix_format: MatrixFormat,
    config: ConcretePreconditionerConfig,
    expected: dict[str, object],
) -> None:
    """torchalg has a default for most of them, so a dropped one would run under a wrong label."""
    built = Mock(wraps=getattr(module, constructor))
    monkeypatch.setattr(module, constructor, built)
    sparse = matrix_format is MatrixFormat.CSR
    matrix = dense_spd_matrix_20.to_sparse_csr() if sparse else dense_spd_matrix_20

    create_preconditioner(matrix, config, matrix_format=matrix_format)

    built.assert_called_once_with(**expected)


def test_factory_requires_the_config_model_of_the_requested_type(
    well_conditioned_matrix: torch.Tensor,
) -> None:
    """A type whose parameters live in a dedicated config model refuses a standard config."""
    for requested in (
        PreconditionerType.AMG,
        PreconditionerType.ADAPTIVE_SA_AMG,
        PreconditionerType.BOOTSTRAP_AMG,
        PreconditionerType.NEURAL,
    ):
        config = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
        with pytest.raises(TypeError):
            create_preconditioner(
                well_conditioned_matrix, config.model_copy(update={"type": requested})
            )


# ==============================================================================
# Scheduled Preconditioner Builder Tests
# ==============================================================================


def test_create_scheduled_preconditioner_delayed_schedule_uses_fallback_before_start(
    well_conditioned_matrix: torch.Tensor,
    residual_vector: torch.Tensor,
) -> None:
    """Delayed factory schedules use the identity fallback before activation."""
    primary = JacobiPreconditioner().setup(well_conditioned_matrix)
    schedule = PreconditionerScheduleConfig(start_iter=2, limit_iters=-1)
    result = create_scheduled_preconditioner(primary, schedule, matrix=well_conditioned_matrix)

    early_ctx = PreconditionerContext(iteration=1, residual_norm=1.0, rhs_norm=1.0)
    active_ctx = PreconditionerContext(iteration=2, residual_norm=1.0, rhs_norm=1.0)

    assert_close(result.apply(residual_vector, early_ctx), residual_vector)
    assert_close(
        result.apply(residual_vector, active_ctx),
        torch.tensor([0.25, 2 / 3, 1.5, 2.0], dtype=torch.float64),
    )


def test_create_scheduled_preconditioner_falls_back_to_identity_past_the_limit(
    well_conditioned_matrix: torch.Tensor,
    residual_vector: torch.Tensor,
) -> None:
    """Past the limit the identity fallback replaces a primary that is not the identity."""
    primary = JacobiPreconditioner().setup(well_conditioned_matrix)
    schedule = PreconditionerScheduleConfig(limit_iters=5)
    result = create_scheduled_preconditioner(primary, schedule, matrix=well_conditioned_matrix)

    within_limit = PreconditionerContext(iteration=3, residual_norm=1.0, rhs_norm=1.0)
    past_limit = PreconditionerContext(iteration=10, residual_norm=1.0, rhs_norm=1.0)

    assert_close(
        result.apply(residual_vector, within_limit),
        torch.tensor([0.25, 2 / 3, 1.5, 2.0], dtype=torch.float64),
    )
    assert_close(result.apply(residual_vector, past_limit), residual_vector)
