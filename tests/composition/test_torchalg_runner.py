"""The block tracing adapter around torchalg's batched PCG.

The adapter traces a whole block of right-hand sides in one ``BatchedPCGSolver`` call;
each system's trace must equal the single-RHS ``pcg`` trace it replaces, to rounding
(the batched column dots and block product may sum in another order).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.sparse import csr_array
from torchalg import pcg
from torchalg.monitoring import TraceMode
from torchalg.placement import PlacementProblem, choose_device
from torchalg.preconditioners.base import Placement

from neuralls.composition.solvers import torchalg_runner
from neuralls.composition.solvers.torchalg_runner import trace_pcg_block
from neuralls.domain.generation.interfaces import SolverTrace
from neuralls.shared.types import SystemMatrix

_STEPS = 6
_ROUNDING_RTOL = 1e-10
"""Batched and single-RHS CG differ only in summation order, far below this."""


@pytest.fixture(params=[False, True], ids=["dense", "csr"])
def tracing_system(request: pytest.FixtureRequest, tracing_matrix: np.ndarray) -> SystemMatrix:
    """``tracing_matrix`` in each format the adapter accepts."""
    return csr_array(tracing_matrix) if request.param else tracing_matrix


@pytest.fixture
def single_rhs_traces(tracing_matrix: np.ndarray, tracing_rhs: np.ndarray) -> list[SolverTrace]:
    """The per-system ``pcg`` traces the batched adapter replaces: no stopping test."""
    operator = torch.as_tensor(tracing_matrix)
    traces = []
    for b in tracing_rhs:
        _, info = pcg(
            operator,
            torch.as_tensor(b),
            maxiter=_STEPS,
            rtol=0.0,
            atol=0.0,
            trace_mode=TraceMode.FULL,
            device=torch.device("cpu"),
        )
        assert info.residual_vectors is not None
        assert info.solution_vectors is not None
        traces.append(
            SolverTrace(
                residuals=info.residual_vectors.numpy(), iterates=info.solution_vectors.numpy()
            )
        )
    return traces


def _assert_equal_to_rounding(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(
        actual, expected, rtol=_ROUNDING_RTOL, atol=_ROUNDING_RTOL * np.abs(expected).max()
    )


def test_block_is_placed_once_by_torchalg_cost_policy_even_with_a_gpu(
    tracing_system: SystemMatrix,
    tracing_matrix: np.ndarray,
    tracing_rhs: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visible GPU no longer forces the block onto CUDA: torchalg's policy decides, once.

    The block is small, so the policy keeps it on the CPU.
    """
    n = tracing_matrix.shape[0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    decisions: list[tuple[PlacementProblem, torch.device]] = []

    def _recording_choose_device(problem: PlacementProblem) -> torch.device:
        device = choose_device(problem)
        decisions.append((problem, device))
        return device

    monkeypatch.setattr(torchalg_runner, "choose_device", _recording_choose_device)

    traces = trace_pcg_block(tracing_system, tracing_rhs, iterations=_STEPS)

    expected = (
        PlacementProblem(n=n, nnz=csr_array(tracing_matrix).nnz, kind=Placement.SPMV_BOUND)
        if isinstance(tracing_system, csr_array)
        else PlacementProblem(n=n, nnz=n * n, kind=Placement.DENSE_BOUND)
    )
    assert decisions == [(expected, torch.device("cpu"))]
    assert len(traces) == len(tracing_rhs)


def test_block_traces_equal_single_rhs_pcg_to_rounding(
    tracing_system: SystemMatrix,
    tracing_rhs: np.ndarray,
    single_rhs_traces: list[SolverTrace],
) -> None:
    """Each system's trace is the single-RHS ``pcg`` trace, ``_STEPS + 1`` rows, in row order."""
    traces = trace_pcg_block(tracing_system, tracing_rhs, iterations=_STEPS)

    assert len(traces) == len(single_rhs_traces)
    for trace, reference in zip(traces, single_rhs_traces, strict=True):
        assert trace.residuals.shape == (_STEPS + 1, tracing_rhs.shape[1])
        _assert_equal_to_rounding(trace.residuals, reference.residuals)
        _assert_equal_to_rounding(trace.iterates, reference.iterates)


def test_a_non_finite_matrix_is_refused_once_for_the_block(
    tracing_matrix: np.ndarray, tracing_rhs: np.ndarray
) -> None:
    """The batched solver's validation keeps torchalg's refusal of a non-finite operator."""
    poisoned = tracing_matrix.copy()
    poisoned[3, 3] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        trace_pcg_block(poisoned, tracing_rhs, iterations=_STEPS)
