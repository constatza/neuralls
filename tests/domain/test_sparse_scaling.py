"""CSR-aware scaling and matrix norms must match the dense reference.

Oracle: the dense path (``ndarray`` division and ``np.linalg.norm``). A CSR
result is valid only if it equals the dense result and keeps the sparsity
pattern (``indices``/``indptr``) of its input.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.domain.normalization import matrix_norm, scale_csr_values, scale_factor, scale_matrix
from neuralls.shared.system_scaling import DimensionFactor, GershgorinScaling, NoScaling
from neuralls.shared.types import MatrixNormType

SEED = 20260405
SIZE = 7
DENSITY_MASK_SEED = 11
NORM_TOLERANCE = 1e-12
SUPPORTED_SPARSE_NORMS = (
    MatrixNormType.SPECTRAL,
    MatrixNormType.FROBENIUS,
    MatrixNormType.ONE,
    MatrixNormType.INF,
)


@pytest.fixture
def dense_matrix() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    mask = np.random.default_rng(DENSITY_MASK_SEED).random((SIZE, SIZE)) < 0.4
    return rng.standard_normal((SIZE, SIZE)) * mask


@pytest.fixture
def csr_matrix(dense_matrix: np.ndarray) -> csr_array:
    return csr_array(dense_matrix)


SCALAR_ALPHA = 3.75


@pytest.fixture
def axis_scale() -> np.ndarray:
    return np.random.default_rng(SEED + 1).uniform(0.5, 2.0, size=SIZE)


def test_scalar_and_axis_scales_match_dense_and_keep_the_pattern(
    dense_matrix: np.ndarray, csr_matrix: csr_array, axis_scale: np.ndarray
) -> None:
    expected_scalar = scale_matrix(dense_matrix, SCALAR_ALPHA)
    assert isinstance(expected_scalar, np.ndarray)
    cases = (
        (scale_matrix(csr_matrix, SCALAR_ALPHA), expected_scalar),
        (scale_csr_values(csr_matrix, axis_scale, "row"), dense_matrix / axis_scale[:, None]),
        (scale_csr_values(csr_matrix, axis_scale, "col"), dense_matrix / axis_scale[None, :]),
    )
    for scaled, expected in cases:
        assert isinstance(scaled, csr_array)
        np.testing.assert_allclose(scaled.toarray(), expected, rtol=NORM_TOLERANCE)
        np.testing.assert_array_equal(scaled.indices, csr_matrix.indices)
        np.testing.assert_array_equal(scaled.indptr, csr_matrix.indptr)


def test_a_wrong_length_axis_scale_and_a_csr_nuclear_norm_are_rejected(
    csr_matrix: csr_array,
) -> None:
    with pytest.raises(ValueError):
        scale_csr_values(csr_matrix, np.ones(SIZE + 1), "row")
    with pytest.raises(ValueError):
        matrix_norm(csr_matrix, MatrixNormType.NUCLEAR)


def test_matrix_norm_csr_matches_dense(dense_matrix: np.ndarray, csr_matrix: csr_array) -> None:
    for kind in SUPPORTED_SPARSE_NORMS:
        assert matrix_norm(csr_matrix, kind) == pytest.approx(
            matrix_norm(dense_matrix, kind), rel=NORM_TOLERANCE, abs=NORM_TOLERANCE
        )


def test_the_scale_factor_is_the_gershgorin_bound_times_the_dimension_factor(
    dense_matrix: np.ndarray, csr_matrix: csr_array
) -> None:
    """The default factor is sqrt(n), DimensionFactor.ONE is 1, and no scaling is 1 in all."""
    bound = max(np.abs(dense_matrix).sum(axis=0).max(), np.abs(dense_matrix).sum(axis=1).max())
    for matrix in (dense_matrix, csr_matrix):
        assert scale_factor(matrix, GershgorinScaling()) == pytest.approx(
            bound * np.sqrt(SIZE), rel=1e-14
        )
        assert scale_factor(
            matrix, GershgorinScaling(dimension_factor=DimensionFactor.ONE)
        ) == pytest.approx(bound, rel=1e-14)
    assert scale_factor(csr_matrix, NoScaling()) == 1.0


def test_csr_scaling_never_densifies(csr_matrix: csr_array, toarray_calls: list[int]) -> None:
    scaled = scale_matrix(csr_matrix, scale_factor(csr_matrix, GershgorinScaling()))
    matrix_norm(scaled, MatrixNormType.INF)
    assert isinstance(scaled, csr_array)
    assert toarray_calls == []
