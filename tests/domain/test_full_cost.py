"""`full_cost_seconds` adds offline to online, and states when offline is not known."""

from __future__ import annotations

from neuralls.domain.solver.models.cost import (
    FitFolds,
    Known,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.domain.solver.reporting.full_cost import (
    Complete,
    FullCost,
    OfflineUnavailable,
    full_cost_seconds,
)
from neuralls.shared.types import CostProvenance
from tests.measurement_support import NO_OFFLINE_COST

ONLINE_S = 7.5


def _known(seconds: float) -> Known:
    return Known(seconds, None, CostProvenance.HISTORICAL)


def _generated(seconds: float) -> TrainShareOfGeneration:
    return TrainShareOfGeneration(_known(seconds), TrainShare(1.0, FitFolds.TRAIN))


def test_full_cost_is_offline_plus_online() -> None:
    """A method with no offline stage costs its online time."""
    offline = OfflineStages(generation=_generated(10.0), fit=_known(90.0))

    assert [full_cost_seconds(o, ONLINE_S) for o in (offline, NO_OFFLINE_COST)] == [
        Complete(107.5),
        Complete(ONLINE_S),
    ]


def test_an_unavailable_stage_is_never_read_as_zero() -> None:
    offline = (
        OfflineStages(_generated(10.0), Unavailable("no run id")),
        OfflineStages(Unavailable("no manifest"), _known(90.0)),
        OfflineStages(Unavailable("no manifest"), Unavailable("no run id")),
    )
    full: list[FullCost] = [full_cost_seconds(o, ONLINE_S) for o in offline]

    assert full == [OfflineUnavailable(online_s=ONLINE_S)] * 3
