"""Tests for CG comparison runner orchestration.

This module tests the workflow orchestration functions in cg_runner.py:
- solve_system(): one system solved with the compatible CG variant
- format_results_summary(): Result formatting

Follows project testing principles:
- Use fixtures for all test data (no inline data creation)
- No file IO: every input is built in memory
- Type hints throughout
- Mirror source structure (tests/workflows/ mirrors src/neuralls/workflows/)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from torchalg.models.result import SolverResult
from torchalg.placement import PlacementProblem, choose_device
from torchalg.preconditioners.base import (
    NonLinearPreconditioner,
    Placement,
    PreconditionerContext,
)
from torchalg.preconditioners.implementations import (
    IC0Preconditioner,
    Identity,
    JacobiPreconditioner,
)

from neuralls.domain.presentation.methods import (
    MissingMethodPresentationError,
    StandaloneMethodPresentation,
)
from neuralls.domain.solver.comparison_summary import (
    format_results_summary,
)
from neuralls.domain.solver.models.cg_result import CGComparisonResult
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import ComputeDevice
from tests.solver_support import FAKE_EXECUTION, solve_against_reference

if TYPE_CHECKING:
    from torch import Tensor


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def spd_matrix() -> Tensor:
    """Small 10x10 SPD matrix for testing.

    Returns:
        Well-conditioned SPD matrix
    """
    n = 10
    A = np.random.RandomState(42).rand(n, n)
    spd = A.T @ A + np.eye(n) * 2.0
    return torch.as_tensor(spd, dtype=torch.float64)


@pytest.fixture
def rhs_vector(spd_matrix: Tensor) -> Tensor:
    """Compatible RHS vector for spd_matrix.

    Args:
        spd_matrix: Test matrix fixture

    Returns:
        RHS vector with same dimension as matrix
    """
    return torch.as_tensor(np.random.RandomState(42).rand(spd_matrix.shape[0]), dtype=torch.float64)


@pytest.fixture
def mock_comparison_results() -> dict[str, CGComparisonResult]:
    """Mock comparison results for testing formatters.

    Returns:
        Dict mapping preconditioner names to mock results
    """
    x_sol = np.array([1.0, 2.0, 3.0])
    x0 = np.zeros(3)

    return {
        "jacobi": CGComparisonResult(
            x=x_sol,
            converged=True,
            iterations=10,
            residual=1e-8,
            residual_abs=1e-9,
            residual_history_rel=[1.0, 0.1, 1e-8],
            residual_history_abs=[1.0, 0.1, 1e-9],
            preconditioner="jacobi",
            initial_guess=x0,
            exact_error=1e-10,
            rhs_norm=1.0,
            breakdown=False,
            solve_device=ComputeDevice.CPU,
        ),
        "identity": CGComparisonResult(
            x=x_sol,
            converged=True,
            iterations=20,
            residual=1e-7,
            residual_abs=1e-8,
            residual_history_rel=[1.0, 0.5, 1e-7],
            residual_history_abs=[1.0, 0.5, 1e-8],
            preconditioner="identity",
            initial_guess=x0,
            exact_error=5e-10,
            rhs_norm=1.0,
            breakdown=False,
            solve_device=ComputeDevice.CPU,
        ),
        "failed": CGComparisonResult(
            x=x0,
            converged=False,
            iterations=100,
            residual=0.5,
            residual_abs=0.5,
            residual_history_rel=[1.0, 0.9, 0.5],
            residual_history_abs=[1.0, 0.9, 0.5],
            preconditioner="failed",
            initial_guess=x0,
            exact_error=None,
            rhs_norm=1.0,
            breakdown=True,
            error="breakdown detected",
            solve_device=ComputeDevice.CPU,
        ),
    }


# ==============================================================================
# Tests for solve_system()
# ==============================================================================


def test_solve_system_dispatches_by_preconditioner_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    spd_matrix: Tensor,
    rhs_vector: Tensor,
) -> None:
    """Non-linear preconditioners route to flexible_cg; SPD ones route to pcg."""

    class DummyNonLinearPreconditioner(NonLinearPreconditioner):
        _set_up = False

        @property
        def is_ready(self) -> bool:
            return self._set_up

        def setup(
            self,
            matrix: torch.Tensor,
            context: PreconditionerContext | None = None,
        ) -> DummyNonLinearPreconditioner:
            self._set_up = True
            return self

        def apply(
            self,
            residual: torch.Tensor,
            context: PreconditionerContext | None = None,
        ) -> torch.Tensor:
            return residual

    calls: list[str] = []

    def make_fake_solver(
        label: str,
    ) -> Callable[..., tuple[torch.Tensor, SolverResult]]:
        def fake_solver(*args: object, **kwargs: object) -> tuple[torch.Tensor, SolverResult]:
            calls.append(label)
            return torch.zeros_like(rhs_vector), SolverResult(
                execution=FAKE_EXECUTION,
                converged=True,
                iterations=3,
                residual=1e-8,
                residual_abs=1e-8,
                rhs_norm=float(torch.linalg.vector_norm(rhs_vector)),
                breakdown=False,
                residual_history_rel=(1.0, 1e-8),
                residual_history_abs=(1.0, 1e-8),
                tol=1e-8,
                atol=1e-10,
            )

        return fake_solver

    monkeypatch.setattr(
        "neuralls.domain.solver.comparison.flexible_cg", make_fake_solver("flexible")
    )
    monkeypatch.setattr("neuralls.domain.solver.comparison.pcg", make_fake_solver("pcg"))

    results = [
        solve_against_reference(spd_matrix, rhs_vector, preconditioner)
        for preconditioner in (DummyNonLinearPreconditioner().setup(spd_matrix), Identity())
    ]

    # Each preconditioner solves twice: once timed, once untimed to track the exact energy error.
    assert calls == ["flexible", "flexible", "pcg", "pcg"]
    assert all(result.converged for result in results)


@pytest.mark.parametrize(
    ("preconditioner_type", "kind"),
    [
        (JacobiPreconditioner, Placement.DENSE_BOUND),
        (IC0Preconditioner, Placement.SEQUENTIAL_SWEEP),
    ],
    ids=["jacobi", "ic0"],
)
def test_solve_system_is_placed_by_torchalg_cost_policy_even_with_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
    spd_matrix: Tensor,
    rhs_vector: Tensor,
    preconditioner_type: type[JacobiPreconditioner | IC0Preconditioner],
    kind: Placement,
) -> None:
    """A visible GPU does not decide the solve device: torchalg's policy is consulted once per
    system with the preconditioner's bound, and a small CPU-resident system stays on the CPU."""
    from neuralls.domain.solver import comparison

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    decisions: list[tuple[PlacementProblem, torch.device]] = []

    def _recording_choose_device(problem: PlacementProblem) -> torch.device:
        device = choose_device(problem)
        decisions.append((problem, device))
        return device

    monkeypatch.setattr(comparison, "choose_device", _recording_choose_device)
    n = spd_matrix.shape[0]

    result = solve_against_reference(
        spd_matrix, rhs_vector, preconditioner_type().setup(spd_matrix)
    )

    assert decisions == [(PlacementProblem(n=n, nnz=n * n, kind=kind), torch.device("cpu"))]
    assert result.converged
    assert result.exact_error is not None


# ==============================================================================
# Tests for format_results_summary()
# ==============================================================================


@pytest.fixture
def result_methods() -> dict[str, StandaloneMethodPresentation]:
    """The scientific description of each mock result's method."""
    return {
        "jacobi": StandaloneMethodPresentation(ScientificDescription("Jacobi")),
        "identity": StandaloneMethodPresentation(ScientificDescription("Identity")),
        "failed": StandaloneMethodPresentation(ScientificDescription("Broken preconditioner")),
    }


def test_format_results_summary(
    mock_comparison_results: dict[str, CGComparisonResult],
    result_methods: dict[str, StandaloneMethodPresentation],
) -> None:
    """Each summary line is headed by the method's description, never its id."""
    summary = format_results_summary(
        mock_comparison_results, result_methods, NotationPolicy.default()
    )

    assert summary == (
        "CG comparison results:\n"
        "- Jacobi             status=ok   iters= 10  rel_res=1.000e-08 (abs=1.000e-09)  exact_err=1.000e-10\n"
        "- Identity           status=ok   iters= 20  rel_res=1.000e-07 (abs=1.000e-08)  exact_err=5.000e-10\n"
        "- Broken preconditioner status=fail iters=100  rel_res=5.000e-01 (abs=5.000e-01)  note=breakdown detected  note=breakdown"
    )


def test_format_results_summary_rejects_a_result_without_a_description(
    mock_comparison_results: dict[str, CGComparisonResult],
    result_methods: dict[str, StandaloneMethodPresentation],
) -> None:
    del result_methods["identity"]

    with pytest.raises(MissingMethodPresentationError):
        format_results_summary(mock_comparison_results, result_methods, NotationPolicy.default())
