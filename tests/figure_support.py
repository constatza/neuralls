"""Group figure variants, what each summarizes, and test cards, shared by the figure tests."""

from __future__ import annotations

from collections.abc import Mapping

from neuralls.domain.solver.models.cost import NO_OFFLINE_COST, OfflineStages
from neuralls.domain.solver.models.group_outcomes import GroupReport
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.reporting.figure_card import FigureCard, build_figure_card
from neuralls.platform.reporting.figure_metadata import FigureMetadata
from neuralls.platform.reporting.figure_recipes import (
    FigureVariant,
    GroupFigureRecipe,
    group_recipes,
)
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import PreconditionerName, SessionRunId
from tests.environment_support import SESSION_ENVIRONMENT

GROUP_VARIANTS: tuple[tuple[GroupFigureRecipe, FigureVariant], ...] = tuple(
    (recipe, variant) for recipe in group_recipes() for variant in recipe.variants
)
"""Every group figure variant with its recipe, in registry order."""
VARIANT_BY_STEM: Mapping[str, FigureVariant] = {
    variant.stem: variant for _, variant in GROUP_VARIANTS
}
SESSION_RUN_ID = SessionRunId("session-run")

VARIANT_METRIC: Mapping[str, MetricId] = {
    "ecdf_iterations": MetricId.ITERATIONS,
    "ecdf_solve": MetricId.SOLVE_S,
    "ecdf_online_amortized": MetricId.ONLINE_AMORTIZED_S,
    "performance_profile_solve": MetricId.SOLVE_S,
    "performance_profile_online_amortized": MetricId.ONLINE_AMORTIZED_S,
    "convergence_factor": MetricId.CONVERGENCE_FACTOR,
}
"""The per-system metric of each variant whose figure draws one metric of the observation view."""


def no_offline_cost(report: GroupReport) -> dict[PreconditionerName, OfflineStages]:
    """Every method of ``report`` has nothing to generate or fit."""
    return {summary.method: NO_OFFLINE_COST for summary in report.summaries}


def figure_card(
    stem: str, title: str, metadata: FigureMetadata, notation: NotationPolicy
) -> FigureCard:
    """The card the report sink builds for a figure, in the test session."""
    return build_figure_card(
        stem,
        title,
        metadata,
        session_run_id=SESSION_RUN_ID,
        environment=SESSION_ENVIRONMENT,
        notation=notation,
    )
