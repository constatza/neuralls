"""Tests for ``FigureStyleConfig`` and how its configured values reach a figure's style."""

from __future__ import annotations

import pytest

from neuralls.domain.solver.models.group_outcomes import RecipeProfileReport
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.reporting.distribution_mode import RowLimits
from neuralls.platform.reporting.figure_planning import figure_plans
from neuralls.platform.reporting.group_plots import GroupStyler
from neuralls.shared.scientific_description.policy import NotationPolicy


@pytest.mark.parametrize(
    ("config", "attribute", "expected"),
    [
        (FigureStyleConfig(label_rotation_deg=55.0), "label_rotation_deg", 55.0),
        (
            FigureStyleConfig(min_box_samples=3, min_violin_samples=12),
            "row_limits",
            RowLimits(3, 12),
        ),
        (FigureStyleConfig(show_titles=True), "show_titles", True),
        (FigureStyleConfig(show_titles=False), "show_titles", False),
    ],
    ids=["rotation", "sample_limits", "titles_on", "titles_off"],
)
def test_styler_carries_the_configured_value_into_every_figure_style(
    profile_report: RecipeProfileReport,
    repeated_timing_presentation: GroupPresentation,
    notation: NotationPolicy,
    config: FigureStyleConfig,
    attribute: str,
    expected: object,
) -> None:
    styler = GroupStyler(repeated_timing_presentation, notation, config)
    plans = figure_plans(profile_report, repeated_timing_presentation, "key", {})

    assert plans
    assert {getattr(styler.style(plan), attribute) for plan in plans} == {expected}
