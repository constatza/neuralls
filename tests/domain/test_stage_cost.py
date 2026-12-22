"""`StageCost` variants: only a recorded cost has seconds; not applicable and unavailable do not."""

from __future__ import annotations

from neuralls.domain.solver.models.cost import (
    Known,
    NotApplicable,
    StageCost,
    Unavailable,
    recorded_seconds,
)
from neuralls.shared.types import CostProvenance


def test_recorded_seconds_exists_only_for_a_known_cost() -> None:
    costs: tuple[StageCost, ...] = (
        Known(5.0, None, CostProvenance.HISTORICAL),
        Known(0.0, None, CostProvenance.MEASURED),
        NotApplicable(),
        Unavailable("no record"),
    )
    assert [recorded_seconds(cost) for cost in costs] == [5.0, 0.0, None, None]
