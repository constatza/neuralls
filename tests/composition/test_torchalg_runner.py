"""The block tracing adapter around torchalg's PCG.

torchalg never wraps its own solve loop in ``torch.no_grad()``/``torch.inference_mode()``,
and dataset generation runs thousands of traced solves per binding, so without the guard
every solve builds an unused autograd graph. The adapter also converts and validates the
operator once per block and starts from ``x0 = None``; its traces must equal a plain
``pcg`` call on the operator tensor with an explicit zero guess, bit for bit.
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

_STEPS = 6
_UNREACHABLE = 1e-20


def test_trace_pcg_block_disables_grad_tracking(
    spd_system: tuple[np.ndarray, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``trace_pcg_block`` must call torchalg's ``pcg`` with grad tracking off."""
    matrix, rhs = spd_system
    grad_enabled_during_solve: list[bool] = []
    trace = torch.zeros((1, matrix.shape[0]), dtype=torch.float64)

    def _fake_pcg(_operator: object, b_tensor: torch.Tensor, **_kwargs: object):
        grad_enabled_during_solve.append(torch.is_grad_enabled())
        info = type("Info", (), {"residual_vectors": trace, "solution_vectors": trace})()
        return b_tensor, info

    monkeypatch.setattr("neuralls.composition.solvers.torchalg_runner.pcg", _fake_pcg)

    trace_pcg_block(matrix, rhs, maxiter=5, rtol=1e-6, atol=1e-12)

    assert grad_enabled_during_solve == [False]


@pytest.mark.parametrize("as_csr", [False, True], ids=["dense", "csr"])
def test_block_is_placed_once_by_torchalg_cost_policy_even_with_a_gpu(
    tracing_matrix: np.ndarray,
    tracing_rhs: np.ndarray,
    as_csr: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visible GPU no longer forces the block onto CUDA: torchalg's policy decides, once.

    The block is small, so the policy keeps it on the CPU.
    """
    matrix = csr_array(tracing_matrix) if as_csr else tracing_matrix
    n = tracing_matrix.shape[0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    decisions: list[tuple[PlacementProblem, torch.device]] = []

    def _recording_choose_device(problem: PlacementProblem) -> torch.device:
        device = choose_device(problem)
        decisions.append((problem, device))
        return device

    monkeypatch.setattr(torchalg_runner, "choose_device", _recording_choose_device)

    traces = trace_pcg_block(
        matrix, tracing_rhs, maxiter=_STEPS, rtol=_UNREACHABLE, atol=_UNREACHABLE
    )

    expected = (
        PlacementProblem(n=n, nnz=csr_array(tracing_matrix).nnz, kind=Placement.SPMV_BOUND)
        if as_csr
        else PlacementProblem(n=n, nnz=n * n, kind=Placement.DENSE_BOUND)
    )
    assert decisions == [(expected, torch.device("cpu"))]
    assert len(traces) == len(tracing_rhs)


@pytest.mark.parametrize("as_csr", [False, True], ids=["dense", "csr"])
def test_traces_equal_a_plain_pcg_from_an_explicit_zero_guess(
    tracing_matrix: np.ndarray, tracing_rhs: np.ndarray, as_csr: bool
) -> None:
    """The block traces equal per-system ``pcg`` on the operator tensor with ``x0 = 0``."""
    matrix = csr_array(tracing_matrix) if as_csr else tracing_matrix
    operator = torch.as_tensor(tracing_matrix)
    if as_csr:
        operator = operator.to_sparse_csr()

    traces = trace_pcg_block(
        matrix, tracing_rhs, maxiter=_STEPS, rtol=_UNREACHABLE, atol=_UNREACHABLE
    )

    assert len(traces) == len(tracing_rhs)
    for trace, b in zip(traces, tracing_rhs, strict=True):
        _, info = pcg(
            operator,
            torch.as_tensor(b),
            torch.zeros(len(b), dtype=torch.float64),
            maxiter=_STEPS,
            rtol=_UNREACHABLE,
            atol=_UNREACHABLE,
            trace_mode=TraceMode.FULL,
            device=torch.device("cpu"),
        )
        assert info.residual_vectors is not None
        assert info.solution_vectors is not None
        np.testing.assert_array_equal(trace.residuals, info.residual_vectors.numpy())
        np.testing.assert_array_equal(trace.iterates, info.solution_vectors.numpy())


def test_a_non_finite_matrix_is_refused_once_for_the_block(
    tracing_matrix: np.ndarray, tracing_rhs: np.ndarray
) -> None:
    """The per-block validation keeps torchalg's refusal of a non-finite operator."""
    poisoned = tracing_matrix.copy()
    poisoned[3, 3] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        trace_pcg_block(poisoned, tracing_rhs, maxiter=_STEPS, rtol=_UNREACHABLE, atol=_UNREACHABLE)
