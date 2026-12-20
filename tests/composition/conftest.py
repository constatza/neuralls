"""Composition fixtures: on-disk job and data-profile files, small matrices and hdf5 datasets."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.sparse import csr_array, diags, identity, kron

from tests.solver_support import tridiagonal_spd


@pytest.fixture
def tracing_matrix() -> np.ndarray:
    """A 24x24 symmetric positive-definite matrix with a spread spectrum, seeded."""
    factor = np.random.default_rng(7).standard_normal((24, 24))
    return factor @ factor.T + 24.0 * np.eye(24)


@pytest.fixture
def tracing_rhs(tracing_matrix: np.ndarray) -> np.ndarray:
    """Seven independent right-hand sides for ``tracing_matrix``, seeded."""
    return np.random.default_rng(11).standard_normal((7, tracing_matrix.shape[0]))


LAPLACIAN_GRID_SIDE = 8
"""Side of the 2D Laplacian; the system has LAPLACIAN_GRID_SIDE**2 = 64 unknowns."""
TRIDIAGONAL_SIZE = 6


@pytest.fixture
def laplacian_csr() -> csr_array:
    """Symmetric positive-definite 2D 5-point Laplacian as CSR."""
    one_d = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(LAPLACIAN_GRID_SIDE, LAPLACIAN_GRID_SIDE))
    eye = identity(LAPLACIAN_GRID_SIDE, format="csr")
    return csr_array(kron(eye, one_d) + kron(one_d, eye))


@pytest.fixture
def tridiagonal() -> torch.Tensor:
    """A small dense SPD tridiagonal matrix every preconditioner kind can set up on."""
    return tridiagonal_spd(TRIDIAGONAL_SIZE)
