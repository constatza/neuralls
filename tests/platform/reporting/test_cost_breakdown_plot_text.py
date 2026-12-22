"""Segment order and bar wording of the cost-breakdown figure, as pure functions."""

from __future__ import annotations

from neuralls.platform.reporting.cost_breakdown_plot import (
    CostSegment,
    cost_bar_label,
    cost_bar_text,
    cost_segments,
)

COMPLETE_ROW = {
    "generation_status": "known",
    "fit_status": "known",
    "fit_origin": "job",
    "full_s": 102.5,
    "full_status": "complete",
}


def test_the_bar_stacks_offline_stages_before_online_ones() -> None:
    assert cost_segments() == (
        CostSegment.GENERATION,
        CostSegment.FIT,
        CostSegment.SETUP,
        CostSegment.SOLVE,
    )


def test_a_full_cost_with_an_unavailable_stage_names_the_stages_and_states_no_number() -> None:
    def label(generation: str, fit: str) -> str:
        row = {
            "generation_status": generation,
            "fit_status": fit,
            "full_s": None,
            "full_status": "offline_unavailable",
        }
        return cost_bar_label(row)

    assert [
        label("known", "unavailable"),
        label("unavailable", "known"),
        label("unavailable", "unavailable"),
    ] == [
        "full cost unknown: offline fit unavailable",
        "full cost unknown: generation unavailable",
        "full cost unknown: generation and offline fit unavailable",
    ]


UNKNOWN_FULL_COST = {
    "fit_status": "unavailable",
    "full_s": None,
    "full_status": "offline_unavailable",
}


def test_the_text_above_a_bar_adds_the_fit_origin_to_the_full_cost() -> None:
    rows = (
        {"fit_origin": "job"},
        {"fit_origin": "inline"},
        {"fit_origin": "none"},
        UNKNOWN_FULL_COST,
    )

    assert [cost_bar_text({**COMPLETE_ROW, **row}) for row in rows] == [
        "102.5 s\nfit job",
        "102.5 s\nfit in comparison, measured",
        "102.5 s",
        # an unknown full cost keeps its note first
        "full cost unknown: offline fit unavailable\nfit job",
    ]
