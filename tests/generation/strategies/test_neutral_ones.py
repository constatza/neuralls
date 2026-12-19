"""Tests for neutral_ones strategy."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from neuralls.domain.generation.strategies.neutral_ones import (
    NeutralOnesConfig,
    NeutralOnesStrategy,
)


@pytest.fixture
def sample_matrix() -> np.ndarray:
    """Create a simple 3x3 test matrix."""
    return np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)


@pytest.mark.parametrize("samples", [1, 3])
def test_neutral_ones_solutions_are_ones_and_rhs_is_a_times_ones(
    sample_matrix: np.ndarray, samples: int
) -> None:
    result = NeutralOnesStrategy().generate(
        matrix=sample_matrix, cfg={"samples": samples, "seed": 42}, archive=None
    )

    assert result.solutions is not None
    assert result.rhs is not None
    np.testing.assert_array_equal(result.solutions, np.ones((samples, 3)))
    np.testing.assert_allclose(result.rhs, np.tile(sample_matrix @ np.ones(3), (samples, 1)))


def test_neutral_ones_config_rejects_negative_samples() -> None:
    with pytest.raises(ValidationError):
        NeutralOnesConfig(samples=-2, seed=42, shuffle=True)
