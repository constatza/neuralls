"""Adapters that map neuralls workflow inputs to torchalg solver calls."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_array
from torchalg import BatchedPCGSolver
from torchalg.placement import choose_device, placement_problem

from neuralls.domain.generation.interfaces import FinalIterates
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


def solve_pcg_block(A: SystemMatrix, rhs: NDArray[np.float64], *, iterations: int) -> FinalIterates:
    """Run exactly ``iterations`` CG steps from ``x_0 = 0`` on every row of ``rhs``.

    The whole block is one torchalg ``BatchedPCGSolver().solve`` call: the right-hand
    sides are the columns of one ``(n, k)`` block, so each step costs one sparse-dense
    product for all systems instead of one product per system, and only the final
    iterate is kept. Each column keeps its own step lengths and equals a single-RHS
    ``pcg`` run up to rounding (the column dots and the block product may sum in another
    order). There is no tolerance and no stopping test; a column whose residual reaches
    exactly zero first breaks down and comes back non-finite. The residual
    ``b - A x`` is computed once, after the solve. The operator is converted once per
    block, validated (square, finite) once by the batched solver, and placed once by
    torchalg's cost policy (``choose_device`` on the CPU-resident operator: CUDA only
    where the GPU is expected to beat the CPU); the block is moved to that device, as
    the batched solver does not place its operands.

    Args:
        A: System matrix, dense or CSR; a CSR matrix is never densified.
        rhs: Right-hand sides, shape (systems, n).
        iterations: CG steps per system.

    Returns:
        The final iterate and residual of every row of ``rhs``, in row order.

    Raises:
        ValueError: If ``A`` is not square or holds a non-finite entry, or ``rhs`` holds
            a non-finite entry.
    """
    operator = _to_torch_operator(A)
    device = choose_device(placement_problem(operator, None))
    operator = operator.to(device)
    # Contiguous columns: the block product runs faster than on the transposed view.
    block = torch.as_tensor(rhs, dtype=TORCH_VALUE_DTYPE).T.contiguous().to(device)
    iterates = BatchedPCGSolver().solve(operator, block, iterations=iterations)
    with torch.inference_mode():
        residuals = block - operator @ iterates
    # (n, systems) -> (systems, n): one row per row of rhs.
    return FinalIterates(iterates=iterates.T.cpu().numpy(), residuals=residuals.T.cpu().numpy())
