"""Zero-masks: support size and application."""

from __future__ import annotations

import numpy as np
import pytest

from neuralls.domain.masking import apply_mask, random_support_mask

SEED = 123
DIM = 50


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def test_support_size_is_the_rounded_density_and_at_least_one(
    rng: np.random.Generator,
) -> None:
    sizes = {}
    for density in (0.1, 0.5, 0.26, 1e-6):
        mask = random_support_mask(DIM, density, rng)
        assert mask.dtype == np.bool_
        assert mask.shape == (DIM,)
        sizes[density] = int(mask.sum())

    assert sizes == {0.1: 5, 0.5: 25, 0.26: 13, 1e-6: 1}


def test_apply_mask_zeros_outside_the_support_and_keeps_values_inside() -> None:
    vector = np.arange(1.0, 6.0)
    mask = np.array([True, False, True, False, False])

    masked = apply_mask(vector, mask)

    np.testing.assert_array_equal(masked, [1.0, 0.0, 3.0, 0.0, 0.0])
    np.testing.assert_array_equal(vector, np.arange(1.0, 6.0))
