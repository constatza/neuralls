"""Legend and axis wording of the break-even and convergence-factor figures, as pure functions."""

from __future__ import annotations

import pytest

from neuralls.domain.benchmarking.cost_curves import BreakEvenState
from neuralls.platform.reporting.seaborn_cost_curves import (
    InconsistentBreakEvenError,
    break_even_legend,
)


def test_a_compared_method_states_where_or_whether_it_breaks_even() -> None:
    assert [
        break_even_legend("AMG", BreakEvenState.BREAKS_EVEN, 18.75),
        break_even_legend("AMG", BreakEvenState.BREAKS_EVEN, 0.0),
        break_even_legend("AMG", BreakEvenState.NEVER, None),
        break_even_legend("AMG", BreakEvenState.NO_COMMON_SYSTEMS, None),
    ] == [
        "AMG: breaks even at n* = 18.8 RHS",
        "AMG: breaks even at n* = 0.0 RHS",
        "AMG: never breaks even (not faster per RHS)",
        "AMG: no systems in common with the reference",
    ]


@pytest.mark.parametrize(
    ("state", "breakeven_online_amortized"),
    [(BreakEvenState.BREAKS_EVEN, None), (BreakEvenState.NEVER, 3.0)],
)
def test_a_break_even_count_contradicting_its_state_is_rejected(
    state: BreakEvenState, breakeven_online_amortized: float | None
) -> None:
    with pytest.raises(InconsistentBreakEvenError):
        break_even_legend("AMG", state, breakeven_online_amortized)
