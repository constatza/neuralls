"""Process-parallel block tracing returns the serial traces, to rounding and in row order.

A chunk is a narrower batched block than the whole, and the batched column dots and block
product may sum in another order at another width, so equality is to rounding, not bitwise.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.composition.solvers import parallel_tracing
from neuralls.composition.solvers.parallel_tracing import (
    MIN_PARALLEL_ROWS,
    ParallelTracingSolver,
    block_chunks,
    tracing_solver,
)
from neuralls.composition.solvers.torchalg_runner import trace_pcg_block

_STEPS = 6
_ROUNDING_RTOL = 1e-12
"""Chunked and whole-block traces differ only in summation order, far below this."""
_WORKERS = 3
_BLOCK_SEED = 11


def _assert_equal_to_rounding(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(
        actual, expected, rtol=_ROUNDING_RTOL, atol=_ROUNDING_RTOL * np.abs(expected).max()
    )


def _block(tracing_matrix: np.ndarray, rows: int) -> np.ndarray:
    return np.random.default_rng(_BLOCK_SEED).standard_normal((rows, tracing_matrix.shape[0]))


@pytest.fixture
def wide_block(tracing_matrix: np.ndarray) -> np.ndarray:
    """Enough systems to go to the pool, in chunks of unequal size."""
    return _block(tracing_matrix, MIN_PARALLEL_ROWS + 1)


@pytest.fixture
def narrow_block(tracing_matrix: np.ndarray) -> np.ndarray:
    """One system fewer than a block worth sending to the pool."""
    return _block(tracing_matrix, MIN_PARALLEL_ROWS - 1)


def test_parallel_traces_equal_the_serial_traces_in_row_order(
    tracing_matrix: np.ndarray, wide_block: np.ndarray
) -> None:
    """A block split over three workers gives the serial block's traces to rounding."""
    matrix = csr_array(tracing_matrix)
    serial = trace_pcg_block(matrix, wide_block, iterations=_STEPS)

    with tracing_solver(_WORKERS) as solver:
        parallel = solver(matrix, wide_block, iterations=_STEPS)

    assert len(parallel) == len(serial)
    for left, right in zip(parallel, serial, strict=True):
        _assert_equal_to_rounding(left.residuals, right.residuals)
        _assert_equal_to_rounding(left.iterates, right.iterates)


def test_one_worker_is_the_serial_solver() -> None:
    """A single worker solves in this process, with no pool to start."""
    with tracing_solver(1) as solver:
        assert solver is trace_pcg_block


def test_a_parallel_solver_refuses_fewer_than_two_workers() -> None:
    """A one-worker pool is a misconfiguration; ``tracing_solver`` handles that case."""
    with pytest.raises(ValueError, match="at least 2 workers"):
        ParallelTracingSolver(1)


@pytest.mark.parametrize(
    ("rows", "workers", "expected"),
    [
        pytest.param(1, 6, 1, id="one-row"),
        pytest.param(MIN_PARALLEL_ROWS - 1, 6, 1, id="below-the-pool-minimum"),
        pytest.param(MIN_PARALLEL_ROWS, 6, 6, id="one-chunk-per-worker"),
        pytest.param(
            MIN_PARALLEL_ROWS, 2 * MIN_PARALLEL_ROWS, MIN_PARALLEL_ROWS, id="one-per-system"
        ),
    ],
)
def test_a_block_below_the_pool_minimum_is_one_chunk(
    rows: int, workers: int, expected: int
) -> None:
    """Sending a block to the pool costs more than a few systems take to solve here."""
    assert block_chunks(rows, workers) == expected


class _RefusingPool:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("a block below the pool minimum must not start the pool")


def test_a_block_of_one_chunk_is_solved_in_this_process(
    tracing_matrix: np.ndarray, narrow_block: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One chunk is the serial solve: no pool, no copy of the matrix to a worker."""
    monkeypatch.setattr(parallel_tracing, "ProcessPoolExecutor", _RefusingPool)
    matrix = csr_array(tracing_matrix)
    serial = trace_pcg_block(matrix, narrow_block, iterations=_STEPS)

    with tracing_solver(_WORKERS) as solver:
        traces = solver(matrix, narrow_block, iterations=_STEPS)

    for left, right in zip(traces, serial, strict=True):
        np.testing.assert_array_equal(left.residuals, right.residuals)
        np.testing.assert_array_equal(left.iterates, right.iterates)
