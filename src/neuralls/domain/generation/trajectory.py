"""Final snapshot states shared by the CG-error and Jacobi-probe strategies.

The two POD snapshot sources differ only in how a probe ``z`` is propagated:

- CG errors: ``b = A z``, ``x_0 = 0``, exactly ``stop`` CG iterations, one row
  ``(r_k, e_k)`` with ``k = stop``, ``e_k = z - x_k`` and ``r_k = b - A x_k`` as the
  solver returns it (``r_k = A e_k`` in exact arithmetic).
- Jacobi probes: ``e_k = (I - omega D^-1 A)^k z`` with ``k = stop`` (the weighted-Jacobi
  error propagation on ``A y = 0``), one row ``(A e_k, e_k)``.

Only the state after ``stop`` steps is kept; no intermediate step is ever stored. A CG
run that breaks down before ``stop`` is refused, and each row may be scaled by a power
of its error norm (``scale_rows``). Every function is pure: the CG solver is injected.
"""

from __future__ import annotations

from typing import Literal, assert_never

import numpy as np
import torch
from scipy.sparse import csr_array
from torchalg.preconditioners.implementations.pod import apply_jacobi_damping
from torchalg.sparse.preconditioners.amg.smoothers import JacobiSmoother as SparseJacobiSmoother

from neuralls.domain.normalization import ErrorTraceSamples, ResidualTraceSamples
from neuralls.shared.types import SystemMatrix

from .interfaces import FinalIterateSolverCallable
from .strategy_configs import (
    NormSnapshotScaling,
    NoSnapshotScaling,
    ProbeDistribution,
    SnapshotScaling,
)
from .transforms import ComputeRhsTransform


class TrajectoryShortfallError(RuntimeError):
    """A base system's CG run broke down before its ``stop`` steps.

    Row budgets count one row per base system, the state after exactly ``stop`` steps.
    A run whose residual reaches exactly zero earlier has no such state (its step length
    turns ``0 / 0``), and keeping its non-finite row would hide that, so the generation
    fails instead.

    Attributes:
        system: Position of the first broken-down base system in the solver input.
        stop: The step count the run did not reach.
    """

    def __init__(self, system: int, stop: int) -> None:
        super().__init__(
            f"base system {system} broke down before stop={stop}: its residual reached "
            "zero earlier, so it has no state after stop steps"
        )
        self.system = system
        self.stop = stop


def draw_probes(
    rng: np.random.Generator, count: int, n: int, distribution: ProbeDistribution
) -> np.ndarray:
    """Draw ``count`` probe vectors of length ``n``, not normalized.

    Args:
        rng: Seeded random generator; the draw consumes its stream.
        count: Number of probe vectors.
        n: Vector length (the system dimension).
        distribution: ``"gaussian"`` (standard normal entries) or ``"rademacher"``
            (uniform +-1 entries).

    Returns:
        Probes, shape (count, n), dtype float64.
    """
    match distribution:
        case "gaussian":
            return rng.standard_normal((count, n))
        case "rademacher":
            return rng.choice([-1.0, 1.0], size=(count, n))
        case _:
            assert_never(distribution)


_SOLVER_BLOCK_BYTES = 2 * 2**20
"""Bound on one ``(n, systems)`` float64 block handed to the solver in one call. A
strategy's whole row budget reaches ``cg_final_errors`` at once, and the batched solver
keeps a few blocks of that shape (right-hand sides, iterate, residual, direction,
product), so its working memory stays a small multiple of this bound whatever the
budget.

The bound is set by speed, not memory: every CG step streams those blocks several times,
and once they outgrow the last-level cache each pass runs at DRAM bandwidth. On a
6-core CPU with a 32 MiB L3, 258 systems of 50 steps took 0.11 s at 2 MiB against
0.25 s at 64 MiB (2-D Laplacian, n = 3136), 0.86 s against 6.48 s (n = 40000) and
3.1 s against 14.3 s (n = 90000).
shortcut: tuned on one 32 MiB-L3 machine; derive it from the cache size if a machine
with a much smaller last-level cache generates datasets."""


def _systems_per_solver_call(n: int) -> int:
    """Systems per solver call whose ``(n, systems)`` block fits ``_SOLVER_BLOCK_BYTES``."""
    return max(1, _SOLVER_BLOCK_BYTES // (n * np.dtype(np.float64).itemsize))


def _require_finite_rows(residuals: np.ndarray, iterates: np.ndarray, stop: int) -> None:
    """Raise on the first system whose final residual or iterate is non-finite.

    Raises:
        TrajectoryShortfallError: If a system broke down before ``stop`` steps.
    """
    finite = np.isfinite(residuals).all(axis=1) & np.isfinite(iterates).all(axis=1)
    broken = np.flatnonzero(~finite)
    if broken.size:
        raise TrajectoryShortfallError(int(broken[0]), stop)


def cg_final_errors(
    matrix: SystemMatrix,
    rhs: np.ndarray,
    solutions: np.ndarray,
    stop: int,
    solver: FinalIterateSolverCallable,
) -> ErrorTraceSamples:
    """Run exactly ``stop`` CG steps from ``x_0 = 0`` on every ``(b, x*)`` pair.

    Args:
        matrix: System matrix A.
        rhs: Right-hand sides b, shape (systems, n).
        solutions: Known solutions x*, shape (systems, n); the errors are ``x* - x_k``.
        stop: CG steps per system.
        solver: Block final-iterate CG solver. It is called on consecutive blocks of
            systems whose ``(n, systems)`` block fits ``_SOLVER_BLOCK_BYTES``.

    Returns:
        The ``(r_k, x_k, e_k)`` row of every system after ``stop`` steps, in system order.

    Raises:
        TrajectoryShortfallError: If a system breaks down before ``stop`` steps.
    """
    iterates = np.empty_like(rhs, dtype=np.float64)
    residuals = np.empty_like(rhs, dtype=np.float64)
    block = _systems_per_solver_call(matrix.shape[0])
    for block_start in range(0, len(rhs), block):
        rows = slice(block_start, block_start + block)
        final = solver(matrix, rhs[rows], iterations=stop)
        iterates[rows] = final.iterates
        residuals[rows] = final.residuals
    _require_finite_rows(residuals, iterates, stop)
    return ErrorTraceSamples(
        residuals=residuals,
        solutions_current=iterates,
        errors=solutions - iterates,
        true_solutions=solutions,
    )


def _sparse_damped_probes(
    matrix: csr_array, probes: torch.Tensor, *, omega: float | None, steps: int
) -> torch.Tensor:
    """Weighted-Jacobi damping for a CSR matrix, without densifying it.

    Mirrors ``apply_jacobi_damping`` (dense torch only) with the torchalg sparse
    ``JacobiSmoother``, which accepts a torch CSR operator. The operator is built from
    the scipy buffers directly, so the O(n^2) dense copy never exists.

    Args:
        matrix: Square SPD system matrix in CSR format.
        probes: Batch of vectors to damp, shape (n_vectors, n_dofs).
        omega: Jacobi damping factor; ``None`` selects torchalg's spectral rule.
        steps: Number of damping sweeps per vector.

    Returns:
        torch.Tensor: Damped vectors after ``steps`` sweeps, shape (n_vectors, n_dofs).
    """
    operator = torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.int64),
        torch.as_tensor(matrix.indices, dtype=torch.int64),
        torch.as_tensor(matrix.data),
        size=matrix.shape,
        check_invariants=True,
    )
    smoother = SparseJacobiSmoother(omega=omega).prepare(operator)
    # Every probe sweeps at once as one (n_dofs, n_vectors) block: one sparse
    # matrix-matrix product per sweep instead of one per probe. The block product
    # may sum a row in another order than the vector product, so rows can differ
    # from a probe-at-a-time sweep by roundoff only.
    columns = probes.T.contiguous()
    return smoother.smooth(torch.zeros_like(columns), columns, steps).T


def _damped_probes(
    matrix: SystemMatrix, probes: np.ndarray, *, omega: float | None, steps: int
) -> np.ndarray:
    """Dispatch the Jacobi damping on the matrix format.

    Dense input uses the torchalg dense helper; CSR input uses the sparse smoother,
    so the matrix is never densified.

    Args:
        matrix: System matrix, dense ndarray or scipy csr_array.
        probes: Probe vectors, shape (n_vectors, n_dofs).
        omega: Jacobi damping factor; ``None`` selects the spectral rule.
        steps: Number of damping sweeps per vector.

    Returns:
        Damped vectors after ``steps`` sweeps, shape (n_vectors, n_dofs).
    """
    probes_t = torch.as_tensor(probes)
    match matrix:
        case np.ndarray():
            damped = apply_jacobi_damping(
                probes_t, torch.as_tensor(matrix), omega=omega, steps=steps
            )
        case csr_array():
            damped = _sparse_damped_probes(matrix, probes_t, omega=omega, steps=steps)
    return damped.numpy()


def jacobi_final_probes(
    matrix: SystemMatrix,
    probes: np.ndarray,
    stop: int,
    omega: float | None,
) -> ResidualTraceSamples:
    """Damp every probe by exactly ``stop`` weighted-Jacobi sweeps.

    Args:
        matrix: System matrix A.
        probes: Initial errors z, shape (probes, n), in the matrix dtype.
        stop: Sweeps per probe.
        omega: Jacobi damping factor; ``None`` selects torchalg's spectral rule.

    Returns:
        The ``(A e_k, e_k)`` row of every probe after ``stop`` sweeps, in probe order.
    """
    errors = _damped_probes(matrix, probes, omega=omega, steps=stop)
    return ResidualTraceSamples(
        residuals=ComputeRhsTransform(matrix).transform(errors), solutions=errors
    )


def _error_norms(
    residuals: np.ndarray, errors: np.ndarray, norm: Literal["l2", "energy"]
) -> np.ndarray:
    """Per-row ``||e_k||_2`` or ``||e_k||_A = sqrt(e_k . r_k)``, using ``r_k = A e_k``.

    Raises:
        ValueError: If an energy norm is requested and some ``e_k . r_k`` is negative
            (A not positive definite).
    """
    match norm:
        case "l2":
            return np.linalg.norm(errors, axis=1)
        case "energy":
            squared = np.einsum("ij,ij->i", errors, residuals)
            if np.any(squared < 0.0):
                raise ValueError(
                    "energy snapshot scaling needs e_k . A e_k >= 0 for every row; "
                    "the matrix is not positive definite"
                )
            return np.sqrt(squared)
        case _:
            assert_never(norm)


def scale_rows(
    residuals: np.ndarray, errors: np.ndarray, scaling: SnapshotScaling
) -> tuple[np.ndarray, np.ndarray]:
    """Scale each row pair by ``c_k = ||e_k||^-power``, keeping ``A e_k = r_k``.

    Both ``r_k`` and ``e_k`` are multiplied by the same ``c_k``, so a training pair stays
    consistent with the matrix that generated it. A zero row has no norm to divide by
    and is left unchanged.

    Args:
        residuals: Rows ``r_k = A e_k``, shape (rows, n).
        errors: Rows ``e_k``, shape (rows, n).
        scaling: The row scaling to apply.

    Returns:
        The scaled ``(residuals, errors)``; the inputs themselves for ``NoSnapshotScaling``.
    """
    match scaling:
        case NoSnapshotScaling():
            return residuals, errors
        case NormSnapshotScaling(norm=norm, power=power):
            norms = _error_norms(residuals, errors, norm)
            nonzero = norms > 0.0
            scales = np.ones_like(norms)
            scales[nonzero] = norms[nonzero] ** -power
            return residuals * scales[:, None], errors * scales[:, None]
        case _:
            assert_never(scaling)
