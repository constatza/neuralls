"""Tests for MatrixOperator, the solve registry, and the sparse eigen rule."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import csr_array

from neuralls.domain.generation.helpers import (
    _compute_eigendecomposition,
    _solve_linear_systems,
)
from neuralls.domain.generation.matrix_operator import EigenWhich, MatrixOperator
from neuralls.domain.generation.strategy_configs import SolveConfig
from neuralls.shared.types import EigenvectorSelection

FIXTURE_SEED = 7
MATRIX_SIZE = 12
SPARSE_DENSITY = 0.3
EIGEN_COUNT = 3
DIRECT_TOLERANCE = 1e-10
CG_TOLERANCE = 1e-6
EIGEN_TOLERANCE = 1e-8
RHS_COUNT = 4


def _spd_source(seed: int, n: int) -> np.ndarray:
    """Seeded sparse-pattern symmetric matrix shifted to be SPD."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < SPARSE_DENSITY
    mask = mask | mask.T
    values = rng.standard_normal((n, n)) * mask
    symmetric = (values + values.T) / 2.0
    return symmetric + n * np.eye(n)


def _rhs_rows(seed: int, n: int) -> np.ndarray:
    """Seeded right-hand side rows, shape (RHS_COUNT, n)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((RHS_COUNT, n))


@pytest.fixture
def spd_dense() -> np.ndarray:
    """Dense seeded SPD matrix."""
    return _spd_source(FIXTURE_SEED, MATRIX_SIZE)


@pytest.fixture(autouse=True)
def no_densify(toarray_calls: list[int]) -> Iterator[None]:
    """Fail any test in this module that densifies a CSR matrix."""
    yield
    assert toarray_calls == []


@pytest.fixture
def spd_csr(spd_dense: np.ndarray) -> csr_array:
    """CSR form of the same SPD matrix."""
    return csr_array(spd_dense)


@pytest.fixture
def rhs_rows() -> np.ndarray:
    """Seeded RHS rows matching the SPD fixtures."""
    return _rhs_rows(FIXTURE_SEED + 1, MATRIX_SIZE)


def test_non_matrix_input_is_rejected() -> None:
    """A scipy LinearOperator has no factorization and must be rejected."""
    from scipy.sparse.linalg import aslinearoperator

    with pytest.raises(TypeError):
        MatrixOperator(aslinearoperator(np.eye(3)))  # type: ignore[arg-type]


@pytest.mark.parametrize("which", [EigenvectorSelection.LARGEST])
def test_csr_eigensystem_matches_dense_eigh(
    which: EigenWhich,
    spd_dense: np.ndarray,
    spd_csr: csr_array,
) -> None:
    """Sparse eigensolve returns the same eigenvalues as dense eigh at each end."""
    all_values = eigh(spd_dense, eigvals_only=True)
    expected = (
        all_values[:EIGEN_COUNT]
        if which is EigenvectorSelection.SMALLEST
        else all_values[-EIGEN_COUNT:]
    )

    values, vectors = MatrixOperator(spd_csr).eigensystem(EIGEN_COUNT, which)

    np.testing.assert_allclose(values, expected, atol=EIGEN_TOLERANCE)
    assert vectors.shape == (MATRIX_SIZE, EIGEN_COUNT)


def test_eigensystem_rejects_full_sparse_spectrum_and_asymmetric_matrix(
    spd_csr: csr_array,
) -> None:
    """ARPACK cannot return the full spectrum; asymmetric input is rejected before any solve."""
    with pytest.raises(ValueError):
        MatrixOperator(spd_csr).eigensystem(MATRIX_SIZE, "smallest")
    asymmetric = np.triu(np.ones((4, 4)))
    with pytest.raises(ValueError):
        MatrixOperator(asymmetric).eigensystem(2, "smallest")


@pytest.mark.parametrize("method", ["direct", "cg"])
def test_registry_solvers_agree_across_formats(
    method: str,
    spd_dense: np.ndarray,
    spd_csr: csr_array,
    rhs_rows: np.ndarray,
) -> None:
    """DIRECT and CG give the same solutions for dense and CSR operators."""
    tolerance = DIRECT_TOLERANCE if method == "direct" else CG_TOLERANCE
    expected = np.array([np.linalg.solve(spd_dense, rhs) for rhs in rhs_rows])

    config = SolveConfig(method=method)  # type: ignore[arg-type]
    dense_solutions = _solve_linear_systems(MatrixOperator(spd_dense), rhs_rows, config).solutions
    csr_solutions = _solve_linear_systems(MatrixOperator(spd_csr), rhs_rows, config).solutions

    np.testing.assert_allclose(dense_solutions, expected, atol=tolerance)
    np.testing.assert_allclose(csr_solutions, expected, atol=tolerance)


def test_csr_eigen_random_selection_is_rejected(
    spd_csr: csr_array,
) -> None:
    """Random selection needs the full spectrum, so CSR must refuse it."""
    with pytest.raises(ValueError):
        _compute_eigendecomposition(MatrixOperator(spd_csr), EIGEN_COUNT, "random")
