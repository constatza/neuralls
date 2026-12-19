"""Tests for ``CGComparisonResult.error_history_a_rel`` produced by a real comparison run."""

from __future__ import annotations

import itertools

import pytest
import torch
from torchalg.preconditioners.base import Preconditioner

from neuralls.domain.solver import comparison
from neuralls.domain.solver.models.energy_error import ExactEnergyError
from tests.solver_support import solve_against_reference


def test_a_healthy_reference_gives_an_exact_history_from_one_that_never_rises(
    spd_matrix: torch.Tensor,
    rhs: torch.Tensor,
    preconditioners: dict[str, Preconditioner],
) -> None:
    for preconditioner in preconditioners.values():
        result = solve_against_reference(spd_matrix, rhs, preconditioner, rtol=1e-10)
        history = result.error_history_a_rel
        assert history is not None
        assert history[0] == pytest.approx(1.0)
        assert len(history) == len(result.residual_history_rel)
        assert all(b <= a * (1 + 1e-9) for a, b in itertools.pairwise(history))
        assert isinstance(result.energy_error, ExactEnergyError)


def test_timed_solve_never_receives_the_exact_solution(
    monkeypatch: pytest.MonkeyPatch,
    spd_matrix: torch.Tensor,
    rhs: torch.Tensor,
    preconditioners: dict[str, Preconditioner],
) -> None:
    """The error history needs ``x_exact``; tracking it per iteration must not be billed to the solve."""
    real_pcg = comparison.pcg
    exact_given: list[bool] = []

    def recording_pcg(*args: object, **kwargs: object) -> object:
        exact_given.append(kwargs.get("x_exact") is not None)
        return real_pcg(*args, **kwargs)

    monkeypatch.setattr(comparison, "pcg", recording_pcg)

    result = solve_against_reference(spd_matrix, rhs, preconditioners["jacobi"], rtol=1e-10)

    assert exact_given == [False, True]
    assert result.error_history_a_rel is not None
