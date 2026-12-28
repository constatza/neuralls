"""The figure registry covers every kind, and each recipe is complete for its kind of figure."""

from __future__ import annotations

from dataclasses import replace

import pytest

from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.summary import Population
from neuralls.platform.reporting.figure_metadata import (
    GROUP_FIGURE_KINDS,
    SCALING_FIGURE_KINDS,
    FailureTreatment,
    FigureKind,
    Statistic,
    TableKind,
)
from neuralls.platform.reporting.figure_recipes import (
    FIGURE_RECIPES,
    GroupFigureRecipe,
    HistoryFigureRecipe,
    NotAGroupKindError,
    NotAHistoryKindError,
    UnknownFigureVariantError,
    group_recipe,
    history_variant,
    scaling_recipes,
)
from neuralls.platform.reporting.method_figures import METHOD_PLOTS


def test_every_figure_kind_has_one_recipe_of_a_group_a_history_or_a_scaling_figure() -> None:
    group = {k for k, recipe in FIGURE_RECIPES.items() if isinstance(recipe, GroupFigureRecipe)}
    history = {k for k, recipe in FIGURE_RECIPES.items() if isinstance(recipe, HistoryFigureRecipe)}
    scaling = {recipe.kind for recipe in scaling_recipes()}

    assert {kind: recipe.kind for kind, recipe in FIGURE_RECIPES.items()} == {
        kind: kind for kind in FigureKind
    }
    assert (group, history, scaling) == (
        GROUP_FIGURE_KINDS,
        set(METHOD_PLOTS),
        SCALING_FIGURE_KINDS,
    )


def test_the_cost_breakdown_is_one_figure_of_offline_plus_online_totals() -> None:
    recipe = group_recipe(FigureKind.FULL_COST_BREAKDOWN)

    assert [
        (variant.stem, variant.metric, variant.population, variant.statistic)
        for variant in recipe.variants
    ] == [
        (
            "full_cost_breakdown",
            MetricId.ONLINE_S,
            Population.OWN,
            Statistic.FULL_COST,
        )
    ]
    assert recipe.table is TableKind.FULL_COST_BREAKDOWN
    assert recipe.failure_treatment is FailureTreatment.NONE


def test_variant_lookup_rejects_a_variant_the_kind_lacks() -> None:
    with pytest.raises(UnknownFigureVariantError):
        group_recipe(FigureKind.SPEED_RATIO).variant(MetricId.ITERATIONS, Population.OWN)
    with pytest.raises(UnknownFigureVariantError):
        group_recipe(FigureKind.ITERATION_MEANS).variant(MetricId.ITERATIONS, Population.COMMON)


def test_time_mean_variants_are_found_by_metric_and_population() -> None:
    recipe = group_recipe(FigureKind.TIME_MEANS)

    assert {
        (metric, population): recipe.variant(metric, population).stem
        for metric in (MetricId.SOLVE_S, MetricId.ONLINE_AMORTIZED_S, MetricId.ONLINE_S)
        for population in Population
    } == {
        (MetricId.SOLVE_S, Population.OWN): "time_means_solve_own",
        (MetricId.SOLVE_S, Population.COMMON): "time_means_solve_common",
        (MetricId.ONLINE_AMORTIZED_S, Population.OWN): "time_means_online_amortized_own",
        (MetricId.ONLINE_AMORTIZED_S, Population.COMMON): "time_means_online_amortized_common",
        (MetricId.ONLINE_S, Population.OWN): "time_means_online_own",
        (MetricId.ONLINE_S, Population.COMMON): "time_means_online_common",
    }


def test_a_recipe_rejects_two_variants_of_one_metric_and_population() -> None:
    recipe = group_recipe(FigureKind.ITERATION_MEANS)
    (variant,) = recipe.variants

    with pytest.raises(ValueError, match="two variants"):
        replace(recipe, variants=(variant, replace(variant, stem="other")))


def test_a_group_kind_has_no_history_variant_and_a_history_kind_no_group_recipe() -> None:
    with pytest.raises(NotAHistoryKindError):
        history_variant(FigureKind.ECDF_ITERATIONS)
    with pytest.raises(NotAGroupKindError):
        group_recipe(FigureKind.RESIDUAL_HISTORY)
