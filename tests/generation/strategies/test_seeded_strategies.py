"""Behaviour every seeded (rhs, solution) strategy shares, one table row per strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

import neuralls.domain.generation.strategies  # noqa: F401  (registers every strategy)
from neuralls.domain.generation.interfaces import SolvedRows
from neuralls.domain.generation.runner import run_generation
from tests.generation_support import solved_rows


@dataclass(frozen=True, slots=True)
class SeededStrategy:
    """One strategy under test.

    Attributes:
        name: Registered strategy name.
        options: Extra config the strategy needs.
        rhs_is_a_times_solution: Whether ``b = A x`` is checked against the stored rows.
    """

    name: str
    options: dict[str, Any] = field(default_factory=dict)
    rhs_is_a_times_solution: bool = True


STRATEGIES = [
    SeededStrategy("krylov"),
    SeededStrategy("random"),
    SeededStrategy("eigenvector_forward"),
    SeededStrategy("eigenvector_inverse"),
    SeededStrategy("gaussian_inverse", {"mu": 0.0, "sigma": 1.0}),
    SeededStrategy("sinusoidal_field", {"omega": 1.0}, rhs_is_a_times_solution=False),
]


def _generate(
    strategy: SeededStrategy, matrix: np.ndarray, *, samples: int, seed: int
) -> SolvedRows:
    cfg = {"samples": samples, "seed": seed, **strategy.options}
    return solved_rows(run_generation(strategy.name, matrix, cfg=cfg))


@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda strategy: strategy.name)
def test_seeded_strategy_rows_are_consistent_and_seed_determined(
    strategy: SeededStrategy, spd_matrix: np.ndarray
) -> None:
    """One row per sample, ``b = A x`` where it applies, same seed same rows, new seed new rows."""
    first = _generate(strategy, spd_matrix, samples=4, seed=7)
    again = _generate(strategy, spd_matrix, samples=4, seed=7)
    other = _generate(strategy, spd_matrix, samples=4, seed=8)

    n = spd_matrix.shape[0]
    assert first.rhs is not None
    assert first.solutions is not None
    assert (first.rhs.shape, first.solutions.shape) == ((4, n), (4, n))
    if strategy.rhs_is_a_times_solution:
        np.testing.assert_allclose(first.rhs, first.solutions @ spd_matrix.T, rtol=1e-12)
    np.testing.assert_array_equal(first.rhs, again.rhs)
    np.testing.assert_array_equal(first.solutions, again.solutions)
    assert not np.array_equal(first.rhs, other.rhs)
