"""Tests for comparison dataset I/O helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.platform.storage.comparison import load_comparison_matrix


@pytest.fixture
def matrix_file(tmp_path: Path) -> Path:
    """A raw 2x2 matrix stored densely in a .npy file."""
    path = tmp_path / "matrix.npy"
    np.save(path, np.array([[2.0, 0.0], [0.0, 3.0]]))
    return path


def test_comparison_matrix_loads_as_csr(matrix_file: Path) -> None:
    """A densely stored matrix file loads as sparse CSR."""
    matrix = load_comparison_matrix(matrix_file)

    assert isinstance(matrix, csr_array)
    np.testing.assert_array_equal(matrix.toarray(), [[2.0, 0.0], [0.0, 3.0]])
