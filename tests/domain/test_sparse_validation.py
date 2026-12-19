"""Matrix validation for dense and CSR inputs.

The finiteness check on CSR inspects stored values only; implicit zeros are
never stored and cannot be non-finite.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.domain.solver.utils.validation import validate_matrix, validate_rhs_vector

SEED = 20260406
SIZE = 5


@pytest.fixture
def dense_matrix() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    mask = np.random.default_rng(SEED + 1).random((SIZE, SIZE)) < 0.5
    return rng.standard_normal((SIZE, SIZE)) * mask


@pytest.fixture
def csr_matrix(dense_matrix: np.ndarray) -> csr_array:
    return csr_array(dense_matrix)


def _non_square_csr(dense: np.ndarray) -> csr_array:
    return csr_array(np.hstack([dense, np.ones((SIZE, 1))]))


def _csr_with_a_nan_stored_value(dense: np.ndarray) -> csr_array:
    csr = csr_array(dense)
    data = csr.data.copy()
    data[0] = np.nan
    return csr_array((data, csr.indices, csr.indptr), shape=csr.shape)


def _dense_with_an_inf(dense: np.ndarray) -> np.ndarray:
    poisoned = dense.copy()
    poisoned[0, 0] = np.inf
    return poisoned


def test_valid_csr_passes(csr_matrix: csr_array) -> None:
    validate_matrix(csr_matrix)


@pytest.mark.parametrize(
    "poison",
    [_non_square_csr, _csr_with_a_nan_stored_value, _dense_with_an_inf],
    ids=["non-square-csr", "non-finite-stored-csr-value", "non-finite-dense-value"],
)
def test_an_invalid_matrix_is_rejected(
    dense_matrix: np.ndarray, poison: Callable[[np.ndarray], csr_array | np.ndarray]
) -> None:
    with pytest.raises(ValueError):
        validate_matrix(poison(dense_matrix))


def test_rhs_length_checked_against_csr_shape(csr_matrix: csr_array) -> None:
    with pytest.raises(ValueError):
        validate_rhs_vector(np.ones(SIZE + 1), csr_matrix)
