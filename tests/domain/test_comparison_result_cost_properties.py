"""Tests for ``CGComparisonResult``'s derived cost properties."""

from __future__ import annotations

import numpy as np
import pytest

from neuralls.domain.solver.models.cg_result import CGComparisonResult
from neuralls.domain.solver.models.cost import (
    FitFolds,
    Known,
    NotApplicable,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
)
from neuralls.shared.types import ComputeDevice, CostProvenance


@pytest.fixture
def comparison_result_with_cost_data() -> CGComparisonResult:
    """A converged CGComparisonResult with setup/solve time and memory measured."""
    return CGComparisonResult(
        x=np.zeros(10),
        converged=True,
        iterations=5,
        residual=1e-8,
        residual_abs=1e-8,
        residual_history_rel=[1.0, 0.1, 0.01, 0.001, 1e-8],
        residual_history_abs=[1.0, 0.1, 0.01, 0.001, 1e-8],
        preconditioner="jacobi",
        initial_guess=np.zeros(10),
        exact_error=None,
        rhs_norm=1.0,
        breakdown=False,
        setup_cost=2.0,
        setup_peak_memory_bytes=1000,
        solve_time_seconds=1.0,
        solve_peak_memory_bytes=2000,
        solve_device=ComputeDevice.CPU,
    )


@pytest.fixture
def comparison_result_with_offline_cost() -> CGComparisonResult:
    """A converged CGComparisonResult carrying a historical generation
    cost and a freshly-measured setup cost."""
    return CGComparisonResult(
        x=np.zeros(10),
        converged=True,
        iterations=5,
        residual=1e-8,
        residual_abs=1e-8,
        residual_history_rel=[1.0, 0.1, 0.01, 0.001, 1e-8],
        residual_history_abs=[1.0, 0.1, 0.01, 0.001, 1e-8],
        preconditioner="pod",
        initial_guess=np.zeros(10),
        exact_error=None,
        rhs_norm=1.0,
        breakdown=False,
        offline_cost=OfflineStages(
            generation=TrainShareOfGeneration(
                Known(
                    wall_time_seconds=5.0,
                    peak_memory_bytes=500,
                    provenance=CostProvenance.HISTORICAL,
                ),
                TrainShare(1.0, FitFolds.TRAIN),
            ),
            fit=NotApplicable(),
        ),
        setup_cost=2.0,
        setup_peak_memory_bytes=1000,
        solve_time_seconds=1.0,
        solve_peak_memory_bytes=2000,
        solve_device=ComputeDevice.CPU,
    )


@pytest.fixture
def comparison_result_without_cost_data() -> CGComparisonResult:
    """A converged CGComparisonResult with no cost measurements attached."""
    return CGComparisonResult(
        x=np.zeros(10),
        converged=True,
        iterations=5,
        residual=1e-8,
        residual_abs=1e-8,
        residual_history_rel=[1.0, 0.1, 0.01, 0.001, 1e-8],
        residual_history_abs=[1.0, 0.1, 0.01, 0.001, 1e-8],
        preconditioner="jacobi",
        initial_guess=np.zeros(10),
        exact_error=None,
        rhs_norm=1.0,
        breakdown=False,
        solve_device=ComputeDevice.CPU,
    )


@pytest.fixture
def comparison_result_with_zero_iterations() -> CGComparisonResult:
    """A CGComparisonResult where the "identity" baseline converged immediately (0 iterations)."""
    return CGComparisonResult(
        x=np.zeros(10),
        converged=True,
        iterations=0,
        residual=1e-8,
        residual_abs=1e-8,
        residual_history_rel=[1e-8],
        residual_history_abs=[1e-8],
        preconditioner="identity",
        initial_guess=np.zeros(10),
        exact_error=None,
        rhs_norm=1.0,
        breakdown=False,
        solve_time_seconds=0.0,
        solve_peak_memory_bytes=0,
        solve_device=ComputeDevice.CPU,
    )


def test_historical_offline_time_is_explicitly_offline(
    comparison_result_with_offline_cost: CGComparisonResult,
) -> None:
    assert comparison_result_with_offline_cost.offline_time_seconds == 5.0


def test_avg_iteration_time_divides_solve_time_by_iterations(
    comparison_result_with_cost_data: CGComparisonResult,
) -> None:
    assert comparison_result_with_cost_data.avg_iteration_time_seconds == 1.0 / 5


def test_avg_iteration_time_none_with_zero_iterations(
    comparison_result_with_zero_iterations: CGComparisonResult,
) -> None:
    assert comparison_result_with_zero_iterations.avg_iteration_time_seconds is None


def test_peak_memory_bytes_takes_max_of_setup_and_solve(
    comparison_result_with_cost_data: CGComparisonResult,
) -> None:
    assert comparison_result_with_cost_data.peak_memory_bytes == 2000


def test_peak_memory_bytes_none_when_neither_measured(
    comparison_result_without_cost_data: CGComparisonResult,
) -> None:
    assert comparison_result_without_cost_data.peak_memory_bytes is None
