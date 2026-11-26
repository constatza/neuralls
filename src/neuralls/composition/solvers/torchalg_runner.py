"""Adapters that map neuralls workflow inputs to torchalg solver calls."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_array
from torchalg import pcg
from torchalg.monitoring import TraceMode
from torchalg.placement import choose_device, placement_problem
from torchalg.utils.validation import validate_matrix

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


def _trace(info_vectors: torch.Tensor | None) -> NDArray[np.float64]:
    if info_vectors is None:
        raise RuntimeError("torchalg PCG under TraceMode.FULL returned no vector history")
    return info_vectors.detach().cpu().numpy()


def trace_pcg_block(
    A: SystemMatrix,
    rhs: NDArray[np.float64],
    *,
    maxiter: int,
    rtol: float,
    atol: float,
) -> list[SolverTrace]:
    """Run traced torchalg PCG from ``x_0 = 0`` on every row of ``rhs``.

    The operator is converted and checked once for the whole block, not once per
    right-hand side: ``A`` is validated here (square, finite) and handed to ``pcg`` as
    a matvec callable, which torchalg's per-solve validation does not rescan. The
    callable computes ``A @ v`` exactly as torchalg's own operator wrapper does, and
    ``x0`` is left unset, so torchalg starts from ``r_0 = b`` without the ``A x_0``
    product; both give the same iterates bit for bit as an explicit zero guess. The
    block is placed once by torchalg's cost policy (``choose_device`` on the CPU-resident
    operator: CUDA only where the GPU is expected to beat the CPU), the operator moved
    there and that device passed to ``pcg``, since torchalg cannot see inside a matvec
    callable to place it itself.

    torchalg never wraps its solve in ``torch.no_grad()``, so the block runs under
    ``inference_mode``: without it every call builds an autograd graph only to discard
    it, and the accumulating graphs make Python's cyclic GC pauses long.

    Args:
        A: System matrix, dense or CSR; a CSR matrix is never densified.
        rhs: Right-hand sides, shape (systems, n).
        maxiter: Iterations per system.
        rtol: Relative residual tolerance.
        atol: Absolute residual tolerance.

    Returns:
        One residual and iterate history per row of ``rhs``, in row order.

    Raises:
        ValueError: If ``A`` is not square or holds a non-finite entry.
    """
    operator = _to_torch_operator(A)
    device = choose_device(placement_problem(operator, None))
    operator = operator.to(device)
    validate_matrix(operator)

    def matvec(vector: torch.Tensor) -> torch.Tensor:
        return operator @ vector

    traces: list[SolverTrace] = []
    with torch.inference_mode():
        for b in rhs:
            _, info = pcg(
                matvec,
                torch.as_tensor(b, dtype=TORCH_VALUE_DTYPE),
                maxiter=maxiter,
                rtol=rtol,
                atol=atol,
                trace_mode=TraceMode.FULL,
                device=device,
            )
            traces.append(
                SolverTrace(
                    residuals=_trace(info.residual_vectors),
                    iterates=_trace(info.solution_vectors),
                )
            )
    return traces
