from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.linalg import eigh

import neuralls.domain.generation.strategies  # noqa: F401  (registers every strategy)
from neuralls.domain.generation.interfaces import (
    ArchiveData,
    ErrorTraceRows,
    FinalIterateSolverCallable,
    GeneratedSamples,
    ResidualTraceRows,
    SolvedRows,
)
from neuralls.domain.generation.runner import run_generation
from tests.fakes.archive_source import InMemoryArchiveSource

ARCHIVE_SOURCE = InMemoryArchiveSource()


def _pairs(generated: GeneratedSamples) -> tuple[np.ndarray, np.ndarray]:
    """The (rhs, solutions) training pairs one strategy emits, trace rows included."""
    match generated:
        case ErrorTraceRows(error_traces=traces):
            return traces.residuals, traces.errors
        case ResidualTraceRows(residual_traces=traces):
            return traces.residuals, traces.solutions
        case SolvedRows(rhs=rhs, solutions=solutions):
            return rhs, solutions


def _generate(
    matrix: np.ndarray,
    counts: dict[str, int],
    *,
    seed: int = 42,
    overrides: dict[str, dict[str, Any]] | None = None,
    solver_overrides: dict[str, FinalIterateSolverCallable] | None = None,
    archive_solutions: np.ndarray | None = None,
    archive_rhs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run each strategy for its count and stack the rows in mixture order.

    Returns:
        ``(rhs, solutions)``, each of shape (rows, n).
    """
    archive = (
        ArchiveData(lhs=archive_solutions, rhs=archive_rhs)
        if archive_solutions is not None
        else None
    )
    rhs_blocks: list[np.ndarray] = []
    solution_blocks: list[np.ndarray] = []
    for name, count in counts.items():
        if count == 0:
            continue
        cfg = {**(overrides or {}).get(name, {}), "samples": count, "seed": seed}
        generated = run_generation(
            name,
            matrix,
            cfg=cfg,
            solver=(solver_overrides or {}).get(name),
            archive=archive,
            archive_source=ARCHIVE_SOURCE,
        )
        rhs, solutions = _pairs(generated)
        rhs_blocks.append(rhs)
        solution_blocks.append(solutions)
    return np.vstack(rhs_blocks), np.vstack(solution_blocks)


# ========================================================================
# Tests for residuals strategy
# ========================================================================


@pytest.mark.parametrize(
    ("counts", "residuals_options"),
    [
        pytest.param({"normal": 2, "residuals": 2}, {"stop": 3}, id="after-generated"),
    ],
)
def test_residual_trace_rows_satisfy_the_equation(
    small_spd_matrix: np.ndarray,
    archive_solutions: np.ndarray,
    archive_rhs: np.ndarray,
    test_seed: int,
    solver_overrides: dict,
    counts: dict[str, int],
    residuals_options: dict[str, int],
) -> None:
    """One row per requested sample, mixed strategies concatenated, A @ sol = rhs for every row."""
    rhs, solutions = _generate(
        small_spd_matrix,
        counts,
        overrides={"residuals": residuals_options},
        solver_overrides=solver_overrides,
        seed=test_seed,
        archive_solutions=archive_solutions,
        archive_rhs=archive_rhs,
    )

    assert rhs.shape == (sum(counts.values()), small_spd_matrix.shape[0])
    assert solutions.shape == rhs.shape
    np.testing.assert_allclose((small_spd_matrix @ solutions.T).T, rhs, atol=1e-10)


def test_error_strategy_validation(
    small_spd_matrix: np.ndarray,
    test_seed: int,
    solver_overrides: dict,
) -> None:
    """The strategy rejects an archive with too few solutions for its base systems."""
    insufficient_archive = np.array([[0.5, 0.3]], dtype=np.float64)

    with pytest.raises(ValueError):
        _generate(
            small_spd_matrix,
            {"residuals": 8},
            overrides={"residuals": {"stop": 3}},
            solver_overrides=solver_overrides,
            seed=test_seed,
            archive_solutions=insufficient_archive,
        )


# =============================================================================
# EIGENVECTOR STRATEGY TESTS
# =============================================================================

_SPD_2X2 = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)


def _seeded_spd(n: int, seed: int) -> np.ndarray:
    """A seeded, well-conditioned dense SPD matrix."""
    base = np.random.default_rng(seed).standard_normal((n, n))
    return base.T @ base + np.eye(n)


_SPD_10X10 = _seeded_spd(10, seed=0)


@pytest.mark.parametrize(
    ("matrix", "counts", "overrides", "tolerance"),
    [
        pytest.param(
            np.eye(3) * 2.0,
            {"eigenvector_forward": 5},
            {},
            1e-14,
            id="more-samples-than-eigenvectors",
        ),
        pytest.param(
            np.eye(10) * 2.0,
            {"random": 10, "eigenvector_forward": 10},
            {},
            1e-9,
            id="mixed-with-random",
        ),
        pytest.param(
            _SPD_2X2,
            {"eigenvector_inverse": 10},
            {"eigenvector_inverse": {"num_eigenvectors": 2, "include_eigenvectors": False}},
            1e-14,
            id="inverse-combinations-only",
        ),
    ],
)
def test_eigenvector_samples_satisfy_the_equation(
    matrix: np.ndarray,
    counts: dict[str, int],
    overrides: dict[str, dict[str, Any]],
    tolerance: float,
) -> None:
    """Every row of every eigenvector mixture solves A x = b to the stated relative residual."""
    rhs, solutions = _generate(matrix, counts, overrides=overrides)

    rows = sum(counts.values())
    assert rhs.shape == (rows, matrix.shape[0])
    assert solutions.shape == rhs.shape
    relative = np.linalg.norm(rhs - solutions @ matrix.T, axis=1) / np.linalg.norm(rhs, axis=1)
    assert np.all(relative < tolerance)


def test_eigenvector_selection_modes() -> None:
    """Different eigenvalue range selections give different eigenvector subspaces."""
    A = np.diag([1.0, 2.0, 3.0, 4.0])

    _, sols_first = _generate(
        A,
        {"eigenvector_forward": 2},
        overrides={"eigenvector_forward": {"which": "smallest", "num_eigenvectors": 2}},
    )
    _, sols_last = _generate(
        A,
        {"eigenvector_forward": 2},
        overrides={"eigenvector_forward": {"which": "largest", "num_eigenvectors": 2}},
    )

    assert not np.allclose(sols_first, sols_last)


def test_eigenvector_forward_include_eigenvectors() -> None:
    """Including original eigenvectors puts them first, then combinations."""
    A = np.diag([1.0, 2.0, 3.0, 4.0])

    _rhs, solutions = _generate(
        A,
        {"eigenvector_forward": 6},  # 2 eigenvectors + 4 combinations
        overrides={
            "eigenvector_forward": {
                "num_eigenvectors": 2,
                "which": "smallest",
                "include_eigenvectors": True,
            }
        },
    )

    assert solutions.shape == (6, 4)

    # First 2 should be eigenvectors (diagonal matrix -> standard basis)
    _eigenvalues, eigenvectors = eigh(A)
    np.testing.assert_allclose(solutions[:2], eigenvectors[:, :2].T, rtol=1e-10)

    # Remaining 4 should be combinations (not any single eigenvector)
    for i in range(2, 6):
        for j in range(4):
            assert not np.allclose(solutions[i], eigenvectors[:, j])


def test_eigenvector_option_validation() -> None:
    """A non-symmetric matrix and more eigenvectors than its dimension are both rejected."""
    asymmetric = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        _generate(asymmetric, {"eigenvector_forward": 2})
    with pytest.raises(ValueError):
        _generate(
            np.eye(3, dtype=np.float64) * 2.0,
            {"eigenvector_forward": 5},
            overrides={"eigenvector_forward": {"num_eigenvectors": 5}},
        )
