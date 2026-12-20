"""The block final-iterate adapter around torchalg's batched PCG.

The adapter solves a whole block of right-hand sides in one ``BatchedPCGSolver`` call;
each system's final iterate must equal the single-RHS ``pcg`` solution after the same
number of steps, to rounding (the batched column dots and block product may sum in
another order).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.sparse import csr_array
from torchalg import pcg
from torchalg.placement import PlacementProblem, choose_device
from torchalg.preconditioners.base import Placement

from neuralls.composition.solvers import torchalg_runner
from neuralls.composition.solvers.torchalg_runner import _to_torch_operator, solve_pcg_block
from neuralls.domain.generation.interfaces import FinalIterates
from neuralls.domain.generation.trajectory import TrajectoryShortfallError, cg_final_errors
from neuralls.shared.types import SystemMatrix

_STEPS = 6
_ROUNDING_RTOL = 1e-10
"""Batched and single-RHS CG differ only in summation order, far below this."""
_BROKEN_SYSTEM = 2
"""Row of ``tracing_rhs`` zeroed so its CG run breaks down at the first step."""


@pytest.fixture(params=[False, True], ids=["dense", "csr"])
def tracing_system(request: pytest.FixtureRequest, tracing_matrix: np.ndarray) -> SystemMatrix:
    """``tracing_matrix`` in each format the adapter accepts."""
    return csr_array(tracing_matrix) if request.param else tracing_matrix


@pytest.fixture
def single_rhs_finals(tracing_matrix: np.ndarray, tracing_rhs: np.ndarray) -> FinalIterates:
    """The per-system ``pcg`` solutions after ``_STEPS`` steps: no stopping test."""
    operator = torch.as_tensor(tracing_matrix)
    iterates = np.stack(
        [
            pcg(
                operator,
                torch.as_tensor(b),
                maxiter=_STEPS,
                rtol=0.0,
                atol=0.0,
                device=torch.device("cpu"),
            )[0].numpy()
            for b in tracing_rhs
        ]
    )
    return FinalIterates(iterates=iterates, residuals=tracing_rhs - iterates @ tracing_matrix.T)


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

    final = solve_pcg_block(tracing_system, tracing_rhs, iterations=_STEPS)

    expected = (
        PlacementProblem(n=n, nnz=csr_array(tracing_matrix).nnz, kind=Placement.SPMV_BOUND)
        if isinstance(tracing_system, csr_array)
        else PlacementProblem(n=n, nnz=n * n, kind=Placement.DENSE_BOUND)
    )
    assert decisions == [(expected, torch.device("cpu"))]
    assert final.iterates.shape == tracing_rhs.shape


def test_block_final_iterates_equal_single_rhs_pcg_to_rounding(
    tracing_system: SystemMatrix,
    tracing_rhs: np.ndarray,
    single_rhs_finals: FinalIterates,
) -> None:
    """Each row is the single-RHS ``pcg`` state after ``_STEPS`` steps, in row order."""
    final = solve_pcg_block(tracing_system, tracing_rhs, iterations=_STEPS)

    _assert_equal_to_rounding(final.iterates, single_rhs_finals.iterates)
    _assert_equal_to_rounding(final.residuals, single_rhs_finals.residuals)


def test_a_broken_down_system_is_refused_not_kept(
    tracing_system: SystemMatrix, tracing_rhs: np.ndarray
) -> None:
    """A zero right-hand side breaks down at once; its non-finite row is a typed shortfall."""
    rhs = tracing_rhs.copy()
    rhs[_BROKEN_SYSTEM] = 0.0

    with pytest.raises(TrajectoryShortfallError) as raised:
        cg_final_errors(tracing_system, rhs, rhs, _STEPS, solve_pcg_block)

    assert (raised.value.system, raised.value.stop) == (_BROKEN_SYSTEM, _STEPS)


def test_a_non_finite_matrix_is_refused_once_for_the_block(
    tracing_matrix: np.ndarray, tracing_rhs: np.ndarray
) -> None:
    """The batched solver's validation keeps torchalg's refusal of a non-finite operator."""
    poisoned = tracing_matrix.copy()
    poisoned[3, 3] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        solve_pcg_block(poisoned, tracing_rhs, iterations=_STEPS)


def test_to_torch_operator_builds_csr_layout_for_csr_input(laplacian_csr: csr_array) -> None:
    """A CSR input becomes a sparse CSR tensor with the same nnz and shape."""
    operator = _to_torch_operator(laplacian_csr)

    assert operator.layout == torch.sparse_csr
    assert operator.dtype == torch.float64
    assert tuple(operator.shape) == laplacian_csr.shape
    assert operator._nnz() == laplacian_csr.nnz


def test_to_torch_operator_keeps_dense_input_dense(laplacian_csr: csr_array) -> None:
    """A dense input stays a dense float64 tensor."""
    operator = _to_torch_operator(laplacian_csr.toarray())

    assert operator.layout == torch.strided
    assert operator.dtype == torch.float64
