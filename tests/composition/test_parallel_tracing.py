"""Process-parallel block tracing returns the serial traces, bit for bit and in row order."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.composition.solvers.parallel_tracing import ParallelTracingSolver, tracing_solver
from neuralls.composition.solvers.torchalg_runner import trace_pcg_block

_STEPS = 6
_UNREACHABLE = 1e-20
_WORKERS = 3


def test_parallel_traces_equal_the_serial_traces_in_row_order(
    tracing_matrix: np.ndarray, tracing_rhs: np.ndarray
) -> None:
    """Seven systems split over three workers give the serial block's traces exactly."""
    matrix = csr_array(tracing_matrix)
    serial = trace_pcg_block(
        matrix, tracing_rhs, maxiter=_STEPS, rtol=_UNREACHABLE, atol=_UNREACHABLE
    )

    with tracing_solver(_WORKERS) as solver:
        parallel = solver(matrix, tracing_rhs, maxiter=_STEPS, rtol=_UNREACHABLE, atol=_UNREACHABLE)

    assert len(parallel) == len(serial)
    for left, right in zip(parallel, serial, strict=True):
        np.testing.assert_array_equal(left.residuals, right.residuals)
        np.testing.assert_array_equal(left.iterates, right.iterates)


def test_one_worker_is_the_serial_solver() -> None:
    """A single worker solves in this process, with no pool to start."""
    with tracing_solver(1) as solver:
        assert solver is trace_pcg_block


def test_a_parallel_solver_refuses_fewer_than_two_workers() -> None:
    """A one-worker pool is a misconfiguration; ``tracing_solver`` handles that case."""
    with pytest.raises(ValueError, match="at least 2 workers"):
        ParallelTracingSolver(1)
