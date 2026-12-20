"""Tests for _bind_system_inputs helper in comparison run workflow."""

from __future__ import annotations

import pytest
import torch
from torchalg.preconditioners.base import (
    BindableInputs,
    Preconditioner,
    PreconditionerContext,
)

from neuralls.composition.comparison._preconditioner_setup import _bind_system_inputs


class _TrackingPreconditioner(Preconditioner, BindableInputs):
    """Preconditioner that records which extra inputs were bound to it."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self._names = names
        self.bound: dict[str, torch.Tensor] = {}

    @property
    def extra_input_names(self) -> tuple[str, ...]:
        return self._names

    def bind_inputs(self, **inputs: torch.Tensor) -> None:
        self.bound = dict(inputs)

    _set_up = False

    @property
    def is_ready(self) -> bool:
        return self._set_up

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> _TrackingPreconditioner:
        self._set_up = True
        return self

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        return residual.clone()


@pytest.fixture
def system_data() -> dict[str, torch.Tensor]:
    """A 5x5 identity matrix and a 5x2 coordinate array, by input name."""
    return {
        "matrix": torch.eye(5, dtype=torch.float64),
        "coordinates": torch.arange(10.0, dtype=torch.float64).reshape(5, 2),
    }


@pytest.mark.parametrize(
    ("declared", "available", "expected_bound"),
    [
        (("matrix",), ("matrix",), {"matrix"}),
        (("matrix", "coordinates"), ("matrix", "coordinates"), {"matrix", "coordinates"}),
        (("matrix", "coordinates"), ("matrix",), {"matrix"}),
        ((), ("matrix",), set()),
    ],
    ids=["matrix", "multiple-extras", "missing-extra-omitted", "none-declared"],
)
def test_bind_system_inputs_binds_the_declared_and_available_extras(
    system_data: dict[str, torch.Tensor],
    declared: tuple[str, ...],
    available: tuple[str, ...],
    expected_bound: set[str],
) -> None:
    """A preconditioner receives each declared name present in the system data, and no other."""
    precond = _TrackingPreconditioner(declared)

    _bind_system_inputs(precond, {name: system_data[name] for name in available})

    assert set(precond.bound) == expected_bound
    assert all(torch.equal(precond.bound[name], system_data[name]) for name in precond.bound)
