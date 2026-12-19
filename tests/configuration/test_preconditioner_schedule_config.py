"""Tests for shared preconditioner scheduling config fields."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.coarsening import AggregationCoarseningConfig
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)


def test_start_iter_rejects_negative_value() -> None:
    """Preconditioner schedules reject negative activation iterations."""
    with pytest.raises(ValidationError):
        StandardPreconditionerConfig(
            type=PreconditionerType.JACOBI,
            start_iter=-1,
        )


def test_name_collides_for_identical_configs_and_differs_otherwise() -> None:
    """Two configs with identical fields derive the identical name; a differing field changes it."""
    first = AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.25))
    second = AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.25))
    third = AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.5))
    assert first.name == second.name
    assert first.name != third.name
