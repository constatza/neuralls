"""Tests for EigenvectorInverseStrategy (eigenvector_inverse): solver choice and `which`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import neuralls.domain.generation.strategies  # noqa: F401  (registers every strategy)
from neuralls.domain.generation.runner import run_generation
from tests.generation_support import solved_rows


@pytest.mark.parametrize(
    ("options", "tolerance"),
    [
        pytest.param({"which": "largest"}, 1e-10, id="which-largest"),
        pytest.param(
            {"solve_config": {"method": "direct", "assume_pos_def": True}}, 1e-10, id="direct-solve"
        ),
        pytest.param(
            {"solve_config": {"method": "cg", "rtol": 1e-10, "atol": 1e-12, "max_iters": 500}},
            1e-8,
            id="cg-solve",
        ),
    ],
)
def test_eigenvector_inverse_solves_ax_equals_b(
    spd_matrix: np.ndarray, options: dict[str, Any], tolerance: float
) -> None:
    result = solved_rows(
        run_generation("eigenvector_inverse", spd_matrix, cfg={"samples": 3, "seed": 0, **options})
    )

    assert result.rhs is not None
    assert result.solutions is not None
    assert result.rhs.shape == result.solutions.shape == (3, spd_matrix.shape[0])
    np.testing.assert_allclose(
        spd_matrix @ result.solutions.T, result.rhs.T, rtol=tolerance, atol=tolerance
    )
