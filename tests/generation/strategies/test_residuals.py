"""Tests for the residual-error strategy: one final CG row per base system.

Mathematical properties under test:
    - e_k = x_true - x_k  (error = true solution minus the iterate after k = stop steps)
    - r_k = b - A @ x_k   (CG residual definition)
    - r_k = A @ e_k        (holds exactly when b = A @ x_true)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.domain.generation import run_generation
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable
from tests.fakes.archive_source import InMemoryArchiveSource
from tests.generation_support import error_trace_rows

from .conftest import _SolverCallRecorder

ARCHIVE_DIR = Path("archive")


@pytest.fixture
def single_rhs(spd_matrix: np.ndarray) -> np.ndarray:
    """Deterministic RHS vector b for the SPD system."""
    rng = np.random.default_rng(17)
    return rng.standard_normal(spd_matrix.shape[0])


@pytest.fixture
def archive_source() -> InMemoryArchiveSource:
    """An empty in-memory archive."""
    return InMemoryArchiveSource()


@pytest.fixture
def solution_files(
    archive_source: InMemoryArchiveSource, spd_matrix: np.ndarray
) -> tuple[list[Path], str]:
    """Register random solution vectors in memory and return (files, glob_pattern).

    Each stored x is a random vector; RHS b = A @ x is computed by the strategy.
    """
    rng = np.random.default_rng(31)
    n = spd_matrix.shape[0]
    files = [
        archive_source.add(ARCHIVE_DIR / f"sol_{i:03d}.txt", rng.standard_normal(n))
        for i in range(4)
    ]
    return files, str(ARCHIVE_DIR / "sol_*.txt")


# ---------------------------------------------------------------------------
# Shapes: one row per base system
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["single-rhs", "archive"])
def test_residuals_emit_one_row_per_base_system(
    spd_matrix: np.ndarray,
    single_rhs: np.ndarray,
    solution_files: tuple[list[Path], str],
    residual_solver: FinalIterateSolverCallable,
    archive_source: InMemoryArchiveSource,
    mode: str,
) -> None:
    """``samples`` base systems give ``samples`` rows, each the state after ``stop`` steps."""
    n = spd_matrix.shape[0]
    samples = 3
    cfg: dict[str, object] = {"samples": samples, "stop": 4, "seed": 0}
    if mode == "archive":
        cfg["solutions_glob"] = solution_files[1]

    result = error_trace_rows(
        run_generation(
            "residuals",
            spd_matrix,
            cfg=cfg,
            solver=residual_solver,
            single_rhs=single_rhs if mode == "single-rhs" else None,
            archive_source=archive_source,
        )
    )

    et = result.error_traces
    expected = (samples, n)
    assert (result.rhs.shape, result.solutions.shape) == (expected, expected)
    assert (et.residuals.shape, et.solutions_current.shape, et.errors.shape) == (expected,) * 3
    assert et.true_solutions.shape == expected


# ---------------------------------------------------------------------------
# Mathematical correctness
# ---------------------------------------------------------------------------


def test_final_pairs_satisfy_the_error_and_residual_identities(
    spd_matrix: np.ndarray,
    solution_files: tuple[list[Path], str],
    residual_solver: FinalIterateSolverCallable,
    archive_source: InMemoryArchiveSource,
) -> None:
    """e_k = x_true - x_k, r_k = b - A x_k and r_k = A e_k hold for every base system's row."""
    _files, glob_pattern = solution_files
    cfg = {"samples": 4, "stop": 4, "seed": 0, "solutions_glob": glob_pattern}

    result = error_trace_rows(
        run_generation(
            "residuals", spd_matrix, cfg=cfg, solver=residual_solver, archive_source=archive_source
        )
    )

    et = result.error_traces
    x_k = et.solutions_current
    np.testing.assert_allclose(et.errors, et.true_solutions - x_k, rtol=1e-12)
    np.testing.assert_allclose(
        et.residuals, result.rhs - x_k @ spd_matrix.T, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(et.residuals, et.errors @ spd_matrix.T, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Budget and solver calls
# ---------------------------------------------------------------------------


def test_residuals_samples_minus_one_requires_finite_source(
    spd_matrix: np.ndarray,
    single_rhs: np.ndarray,
    residual_solver: FinalIterateSolverCallable,
    archive_source: InMemoryArchiveSource,
) -> None:
    """samples=-1 is rejected for single-RHS mode because the source is unbounded."""
    with pytest.raises(ValueError):
        error_trace_rows(
            run_generation(
                "residuals",
                spd_matrix,
                cfg={"samples": -1, "stop": 4, "seed": 0},
                solver=residual_solver,
                single_rhs=single_rhs,
                archive_source=archive_source,
            )
        )


# ---------------------------------------------------------------------------
# CPU-waste guarantee: solver is never asked to run past `stop`
# ---------------------------------------------------------------------------


def test_residuals_iterations_equal_stop(
    spd_matrix: np.ndarray,
    single_rhs: np.ndarray,
    spy_solver: tuple[FinalIterateSolverCallable, _SolverCallRecorder],
    archive_source: InMemoryArchiveSource,
) -> None:
    """The solver is always called with iterations == config.stop, never more."""
    solver, recorder = spy_solver
    stop = 9
    cfg = {"samples": 4, "stop": stop, "seed": 0}

    error_trace_rows(
        run_generation(
            "residuals",
            spd_matrix,
            cfg=cfg,
            solver=solver,
            single_rhs=single_rhs,
            archive_source=archive_source,
        )
    )

    assert recorder.calls, "solver was never called"
    assert all(m == stop for m in recorder.iterations())


def test_single_rhs_true_solution_is_the_same_for_csr_and_dense(
    spd_matrix: np.ndarray,
    single_rhs: np.ndarray,
    residual_solver: FinalIterateSolverCallable,
    archive_source: InMemoryArchiveSource,
) -> None:
    """The exact solution used as the error target must not depend on the storage format."""
    cfg = {"samples": 2, "stop": 3, "seed": 0}

    dense = error_trace_rows(
        run_generation(
            "residuals",
            spd_matrix,
            cfg=cfg,
            solver=residual_solver,
            single_rhs=single_rhs,
            archive_source=archive_source,
        )
    )
    sparse = error_trace_rows(
        run_generation(
            "residuals",
            csr_array(spd_matrix),
            cfg=cfg,
            solver=residual_solver,
            single_rhs=single_rhs,
            archive_source=archive_source,
        )
    )

    np.testing.assert_allclose(
        sparse.error_traces.true_solutions,
        dense.error_traces.true_solutions,
        rtol=1e-10,
        atol=1e-12,
    )
