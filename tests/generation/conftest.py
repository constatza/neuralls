"""Shared fixtures for generation tests."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from neuralls.domain.generation.interfaces import SolverTrace, TracingSolverCallable
from neuralls.shared.types import SystemMatrix
from tests import generation_support

# Re-exported so these tests share the fixtures with tests/io/generation.
residual_solver = generation_support.residual_solver
solver_overrides = generation_support.solver_overrides
warning_messages = generation_support.warning_messages
solution_block = generation_support.solution_block


@pytest.fixture
def labeled_trajectory() -> Callable[[int], np.ndarray]:
    """Factory building a `(length, 1)` array whose row `i` holds the value `i`.

    Used by `StepWindow` tests to verify selection against arbitrary
    trajectory lengths without needing a real solver/smoother run.
    """

    def _make(length: int) -> np.ndarray:
        return np.arange(length, dtype=np.int64).reshape(length, 1)

    return _make


@pytest.fixture
def make_trace_solver() -> Callable[[Callable[[int], int]], TracingSolverCallable]:
    """Factory for a stub tracing solver whose trajectory length depends on the call.

    ``trace_length(call_idx)`` gives the number of trajectory rows (iterations 0..k)
    the stub records for the ``call_idx``-th base system. Row ``k`` holds the value
    ``k + 1`` so the recorded rows can be checked. The solver returns one trace per
    right-hand side, its residual and iterate histories both that trajectory.
    """

    def _build(trace_length: Callable[[int], int]) -> TracingSolverCallable:
        calls = itertools.count()

        def _trace(n: int) -> SolverTrace:
            length = trace_length(next(calls))
            values = np.arange(1, length + 1, dtype=np.float64).reshape(length, 1)
            trajectory = np.repeat(values, n, axis=1)
            return SolverTrace(residuals=trajectory, iterates=trajectory)

        def _solve(
            A: SystemMatrix,
            rhs: NDArray[np.float64],
            *,
            maxiter: int,
            rtol: float,
            atol: float,
        ) -> list[SolverTrace]:
            del maxiter, rtol, atol
            return [_trace(A.shape[0]) for _ in rhs]

        return _solve

    return _build
