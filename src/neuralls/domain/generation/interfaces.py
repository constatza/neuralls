"""Interfaces and data containers for generation strategies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from neuralls.domain.normalization import ErrorTraceSamples, ResidualTraceSamples
from neuralls.shared.types import SystemMatrix

from .notices import SolveNotice
from .ports import ArchiveSource


@dataclass(frozen=True, slots=True)
class FinalIterates:
    """State of a block of CG runs from ``x_0 = 0`` after exactly ``iterations`` steps.

    Attributes:
        iterates: ``x_k``, one row per system, shape (systems, n).
        residuals: ``r_k = b - A x_k``, aligned with ``iterates``.
    """

    iterates: NDArray[np.float64]
    residuals: NDArray[np.float64]


class FinalIterateSolverCallable(Protocol):
    """Runs exactly ``iterations`` CG steps from ``x_0 = 0`` on every right-hand side.

    There is no tolerance and no stopping test. A system whose residual reaches exactly
    zero before ``iterations`` breaks down: its rows come back non-finite rather than
    stopped early, and the caller rejects them. The systems are independent, so an
    implementation may solve them in any order, together or in parallel; it returns one
    row per row of ``rhs``, in row order.
    """

    def __call__(
        self, A: SystemMatrix, rhs: NDArray[np.float64], *, iterations: int
    ) -> FinalIterates: ...


@dataclass(frozen=True, slots=True)
class SolvedRows:
    """(RHS, solution) pairs, one training row each.

    Attributes:
        matrix: System matrix the rows belong to.
        rhs: Feature rows, shape (rows, n).
        solutions: Target rows, shape (rows, n).
        notices: Outcomes of producing the rows (solve non-convergence, kept invalid pairs).
    """

    matrix: SystemMatrix
    rhs: np.ndarray
    solutions: np.ndarray
    notices: tuple[SolveNotice, ...] = ()

    @property
    def row_count(self) -> int:
        """Training rows emitted."""
        return int(self.rhs.shape[0])


@dataclass(frozen=True, slots=True)
class ResidualTraceRows:
    """Snapshots of ``cg_errors`` and ``jacobi_probes``: the training rows are (r_k, e_k).

    ``k`` is the strategy's ``stop``, one row per probe. ``r_k = A e_k`` for every row (up
    to CG rounding), whatever row scaling was applied.

    Attributes:
        matrix: System matrix the snapshots belong to.
        residual_traces: The final residuals ``r_k`` and errors ``e_k``.
    """

    matrix: SystemMatrix
    residual_traces: ResidualTraceSamples

    @property
    def row_count(self) -> int:
        """Training rows emitted."""
        return int(self.residual_traces.residuals.shape[0])


@dataclass(frozen=True, slots=True)
class ErrorTraceRows:
    """Final CG states: the training rows are (r_k, e_k), one per base system, ``k = stop``.

    Attributes:
        matrix: System matrix the rows belong to.
        rhs: Base-system right-hand sides CG starts from, shape (systems, n).
        solutions: Base-system true solutions, shape (systems, n).
        error_traces: The final residuals and errors, row ``i`` from base system ``i``.
    """

    matrix: SystemMatrix
    rhs: np.ndarray
    solutions: np.ndarray
    error_traces: ErrorTraceSamples

    @property
    def row_count(self) -> int:
        """Training rows emitted."""
        return int(self.error_traces.errors.shape[0])


type GeneratedSamples = SolvedRows | ResidualTraceRows | ErrorTraceRows
"""What one strategy run emits; each variant is one training-row shape."""


class ArchiveField(StrEnum):
    """Closed set of ArchiveData field names, addressable via getattr-based dispatch."""

    LHS = "lhs"
    RHS = "rhs"


@dataclass(frozen=True, slots=True)
class ArchiveData:
    """Container for pre-computed LHS solution and RHS vectors.

    Used when loading from solution archives instead of generating random data.

    Attributes:
        lhs: Solution vectors (x in A @ x = b), shape (N, n)
        rhs: Optional pre-computed RHS vectors (b), shape (N, n)
    """

    lhs: np.ndarray
    rhs: np.ndarray | None = None


@runtime_checkable
class MatrixGenerationStrategy(Protocol):
    """Protocol for strategies that generate from the matrix alone."""

    name: str
    ConfigType: object

    def generate(
        self,
        matrix: SystemMatrix,
        *,
        cfg: dict[str, Any],
        archive: ArchiveData | None = None,
    ) -> GeneratedSamples:
        """Generate samples from matrix.

        Args:
            matrix: System matrix, shape (n, n)
            cfg: Strategy configuration dictionary (validated by strategy)
            archive: Optional pre-computed archive data

        Returns:
            GeneratedSamples with matrix, rhs, solutions, and optional traces
        """
        ...


@runtime_checkable
class ArchiveGenerationStrategy(Protocol):
    """Protocol for strategies that draw their vectors from archive files."""

    name: str
    ConfigType: object

    def generate(
        self,
        matrix: SystemMatrix,
        *,
        cfg: dict[str, Any],
        archive_source: ArchiveSource,
        archive: ArchiveData | None = None,
    ) -> GeneratedSamples:
        """Generate samples from matrix and the archive files ``cfg`` names."""
        ...


@runtime_checkable
class SingleRhsGenerationStrategy(Protocol):
    """Protocol for strategies that support explicit single-RHS generation."""

    name: str
    ConfigType: object

    def generate(
        self,
        matrix: SystemMatrix,
        *,
        cfg: dict[str, Any],
        solver: FinalIterateSolverCallable,
        archive_source: ArchiveSource,
        single_rhs: np.ndarray | None = None,
        archive: ArchiveData | None = None,
    ) -> GeneratedSamples:
        """Generate samples from matrix with an optional shared RHS."""
        ...
