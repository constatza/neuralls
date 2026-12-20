"""Fixtures for domain-level solver tests."""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl
import pytest
import torch
from torchalg.preconditioners.base import Preconditioner
from torchalg.preconditioners.implementations import Identity, JacobiPreconditioner

from neuralls.domain.solver.reporting.observations import MethodFrames, observations_of_methods
from neuralls.shared.types import PreconditionerName
from tests import densify_support, observation_support
from tests.observation_support import MethodEvents

# Re-exported so the sparse-scaling tests share the densify counter with tests/io/generation.
toarray_calls = densify_support.toarray_calls


@pytest.fixture
def spd_matrix() -> torch.Tensor:
    """Seeded well-conditioned SPD matrix (n=20)."""
    generator = torch.Generator().manual_seed(0)
    m = torch.randn(20, 20, dtype=torch.float64, generator=generator)
    return m @ m.T + 20 * torch.eye(20, dtype=torch.float64)


@pytest.fixture
def known_solution() -> torch.Tensor:
    """Seeded ground-truth solution x*."""
    generator = torch.Generator().manual_seed(1)
    return torch.randn(20, dtype=torch.float64, generator=generator)


@pytest.fixture
def rhs(spd_matrix: torch.Tensor, known_solution: torch.Tensor) -> torch.Tensor:
    """Right-hand side generated as b = A x*."""
    return spd_matrix @ known_solution


@pytest.fixture
def preconditioners(spd_matrix: torch.Tensor) -> dict[str, Preconditioner]:
    """Identity and Jacobi preconditioners for the SPD fixture."""
    return {"identity": Identity(), "jacobi": JacobiPreconditioner().setup(spd_matrix)}


@pytest.fixture
def unbalanced_events() -> Mapping[PreconditionerName, MethodEvents]:
    """Domain events of three methods over an unbalanced workload with every outcome."""
    return observation_support.unbalanced_events()


@pytest.fixture
def unbalanced_frames(
    unbalanced_events: Mapping[PreconditionerName, MethodEvents],
) -> Mapping[PreconditionerName, MethodFrames]:
    """The stored frames of the three methods."""
    return {method: events.frames() for method, events in unbalanced_events.items()}


@pytest.fixture
def unbalanced_observations(
    unbalanced_frames: Mapping[PreconditionerName, MethodFrames],
) -> pl.DataFrame:
    """The observation view of all three methods."""
    return observations_of_methods(unbalanced_frames)


@pytest.fixture
def two_method_observations(unbalanced_observations: pl.DataFrame) -> pl.DataFrame:
    """The observation view of ``amg`` and ``jacobi`` only, the pair that share systems."""
    return unbalanced_observations.filter(
        pl.col("method").is_in([observation_support.AMG, observation_support.JACOBI])
    )


@pytest.fixture
def setup_heavy_fast_solver_observations(two_method_observations: pl.DataFrame) -> pl.DataFrame:
    """Two methods where ``amg`` solves ten times faster than in the base workload.

    ``amg`` then averages 0.25 s per common system against 0.65 s for ``jacobi``, while its
    matrix setups (6 s and 12 s) stay far above ``jacobi``'s (1 s and 2 s).
    """
    return two_method_observations.with_columns(
        solve_s=pl.when(pl.col("method") == observation_support.AMG)
        .then(pl.col("solve_s") / 10)
        .otherwise(pl.col("solve_s"))
    )
