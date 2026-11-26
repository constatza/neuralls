"""Adapters that map neuralls workflow inputs to torchalg solver calls."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_array
from torchalg import BatchedPCGSolver, BatchedTrace
from torchalg.placement import choose_device, placement_problem

from neuralls.domain.generation.interfaces import SolverTrace
from neuralls.platform.sparse_io.components import to_components
from neuralls.platform.sparse_io.torch_convert import TORCH_VALUE_DTYPE, to_torch_csr
from neuralls.shared.types import SystemMatrix


def _to_torch_operator(matrix: SystemMatrix) -> torch.Tensor:
    """Convert a workflow system matrix into a float64 torch operator.

    Dense input becomes a dense tensor. CSR input becomes one
    ``torch.sparse_csr_tensor`` built from the scipy buffers without
    densifying, so the O(n^2) memory cost never enters the solve path.

    Args:
        matrix: System matrix in either supported format.

    Returns:
        A dense or CSR float64 tensor of shape ``(n, n)``.
    """
    match matrix:
        case np.ndarray():
            return torch.as_tensor(matrix, dtype=TORCH_VALUE_DTYPE)
        case csr_array():
            return to_torch_csr(to_components(matrix))


def trace_pcg_block(
    A: SystemMatrix, rhs: NDArray[np.float64], *, iterations: int
) -> list[SolverTrace]:
    """Run ``iterations`` steps of traced CG from ``x_0 = 0`` on every row of ``rhs``.

    The whole block is one torchalg ``BatchedPCGSolver().trace`` call: the right-hand
    sides are the columns of one ``(n, k)`` block, so each step costs one sparse-dense
    product for all systems instead of one product per system. Each column keeps its own
    step lengths and equals a single-RHS ``pcg`` trace up to rounding (the column dots and
    the block product may sum in another order). There is no tolerance and no stopping
    test, so a trace has ``iterations + 1`` rows unless its residual reaches exactly zero
    first, where it ends as a single-RHS solve would. The operator is converted
    once per block, validated (square, finite) once by the batched solver, and placed
    once by torchalg's cost policy (``choose_device`` on the CPU-resident operator: CUDA
    only where the GPU is expected to beat the CPU); the block is moved to that device,
    as the batched solver does not place its operands, and the solver runs under
    ``inference_mode`` itself.

    Args:
        A: System matrix, dense or CSR; a CSR matrix is never densified.
        rhs: Right-hand sides, shape (systems, n).
        iterations: CG steps per system.

    Returns:
        One residual and iterate history per row of ``rhs``, in row order.

    Raises:
        ValueError: If ``A`` is not square or holds a non-finite entry, or ``rhs`` holds
            a non-finite entry.
    """
    operator = _to_torch_operator(A)
    device = choose_device(placement_problem(operator, None))
    operator = operator.to(device)
    # Contiguous columns: the block product runs faster than on the transposed view.
    block = torch.as_tensor(rhs, dtype=TORCH_VALUE_DTYPE).T.contiguous().to(device)
    trace = BatchedPCGSolver().trace(operator, block, iterations=iterations)
    lengths = _finite_rows(trace)
    # (steps + 1, n, systems) -> (systems, steps + 1, n): one history per row of rhs.
    residuals = trace.residuals.permute(2, 0, 1).cpu().numpy()
    iterates = trace.iterates.permute(2, 0, 1).cpu().numpy()
    return [
        SolverTrace(residuals=r[:rows], iterates=x[:rows])
        for r, x, rows in zip(residuals, iterates, lengths, strict=True)
    ]


def _finite_rows(trace: BatchedTrace) -> list[int]:
    """Leading finite rows of each column's history.

    A batched column whose residual reaches exactly zero breaks down: its step length is
    ``0 / 0`` and its rows turn non-finite from the next step on. Single-RHS ``pcg`` stops
    at that row instead, so the trace ends there and a trajectory shorter than its window
    is still reported as a shortfall rather than kept as NaN rows.
    """
    finite = trace.residuals.isfinite().all(dim=1) & trace.iterates.isfinite().all(dim=1)
    # argmin returns the first minimum: the first non-finite step of a column.
    first_non_finite = finite.to(torch.uint8).argmin(dim=0)
    return torch.where(finite.all(dim=0), finite.shape[0], first_non_finite).tolist()
