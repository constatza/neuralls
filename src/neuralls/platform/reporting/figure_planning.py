"""The pre-draw plan of every group figure: stems, titles and the card metadata."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import assert_never

import polars as pl

from neuralls.domain.benchmarking.paired import (
    reference_among_methods,
)
from neuralls.domain.benchmarking.profiles import performance_series
from neuralls.domain.solver.models.cost import OfflineStages
from neuralls.domain.solver.models.group_outcomes import (
    GroupReport,
    WorkloadMixtureReport,
)
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.reporting.cohorts import Cohort
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.report_levels import (
    level_name,
)
from neuralls.platform.reporting.benchmark_events import (
    MethodBenchmarkArtifacts,
)
from neuralls.platform.reporting.cohort_variants import cohort_level, cohort_variants
from neuralls.platform.reporting.figure_evidence import (
    FigureInterval,
    NotDrawnByKind,
    intervals_of_breakeven_full,
    intervals_of_means,
    intervals_of_speed_ratios,
    outcome_counts_of,
    setup_sharing_of,
    timing_evidence_of,
)
from neuralls.platform.reporting.figure_metadata import (
    TABLE_SUFFIX,
    FigureKind,
    FigureMetadata,
    FigureMethod,
    FigurePlan,
    FigureTable,
    GroupAggregationRule,
    GroupFigureMetadata,
    NoTable,
    SharedTable,
    SiblingTable,
    Statistic,
    TimingPolicy,
    method_source,
)
from neuralls.platform.reporting.figure_recipes import (
    FIGURE_RECIPES,
    FigureVariant,
    GroupFigureRecipe,
    HistoryFigureRecipe,
    HistoryVariant,
    ScalingFigureRecipe,
    drawn_reference,
    drawn_variants,
)
from neuralls.platform.reporting.scaling_tables import SERIES_FILE
from neuralls.platform.reporting.stored_benchmark import StoredMethod
from neuralls.shared.types import PreconditionerName


def table_of(stem: str, kind: FigureKind) -> FigureTable:
    """The table beside the figure of file stem ``stem``: its recipe's kind, if it writes one."""
    match FIGURE_RECIPES[kind]:
        case GroupFigureRecipe(table=table_kind):
            return SiblingTable(f"{stem}{TABLE_SUFFIX}", table_kind)
        case HistoryFigureRecipe():
            return NoTable()
        case ScalingFigureRecipe():
            return SharedTable(SERIES_FILE)
        case unreachable:
            assert_never(unreachable)


def plan_figure[M: FigureMetadata](
    variant: FigureVariant | HistoryVariant, metadata: M, *, slug: str, stem_suffix: str = ""
) -> FigurePlan[M]:
    """The plan of ``variant`` for the report subject named by ``slug``.

    ``stem_suffix`` ends the stem of one cohort's figure of a variant drawn per cohort.
    """
    return FigurePlan(f"{variant.figure_stem(slug)}{stem_suffix}", variant.title, metadata)


def figure_plans(
    outcome: GroupReport,
    presentation: GroupPresentation,
    file_key: str,
    stored: Mapping[PreconditionerName, StoredMethod],
) -> tuple[FigurePlan[GroupFigureMetadata], ...]:
    """Build every figure's scientific context before drawing.

    ``stored`` holds the method run of each method ``presentation`` lists. A variant is planned
    with the cohort and stem suffix its report level gives it (``cohort_variants.py``).
    """
    level = cohort_level(outcome.label)
    reference = reference_among_methods(outcome.observations, outcome.reference_selection)
    return tuple(
        plan_figure(
            variant,
            _figure_metadata(
                recipe, variant, cohort_variant.cohort, outcome, reference, presentation, stored
            ),
            slug=file_key,
            stem_suffix=cohort_variant.stem_suffix,
        )
        for recipe, variant in drawn_variants(outcome, reference)
        for cohort_variant in cohort_variants(recipe.table, level)
    )


def _figure_metadata(
    recipe: GroupFigureRecipe,
    variant: FigureVariant,
    cohort: Cohort,
    outcome: GroupReport,
    compared_to: PreconditionerName | None,
    presentation: GroupPresentation,
    stored: Mapping[PreconditionerName, StoredMethod],
) -> GroupFigureMetadata:
    dataset_ids = tuple(outcome.dataset_membership)
    recipes = outcome.recipe_membership
    weights = tuple(count / outcome.n_planned_rhs for count in outcome.recipe_counts)
    reference = outcome.reference_selection
    names = sorted(presentation.methods)
    artifacts = MethodBenchmarkArtifacts()
    methods = tuple(
        FigureMethod(name, presentation.methods[name].detailed, stored[name].config_digest)
        for name in names
    )
    sources = tuple(
        method_source(name, stored[name].source, *_source_artifacts(variant.metric, artifacts))
        for name in names
    )
    aggregation_rule = (
        GroupAggregationRule.WORKLOAD_SUM
        if isinstance(outcome, WorkloadMixtureReport)
        else GroupAggregationRule.PER_PLANNED_SYSTEM
    )
    return GroupFigureMetadata(
        cohort=cohort,
        kind=recipe.kind,
        metric_definition=variant.metric_definition,
        metric=variant.metric,
        population=variant.population,
        statistic=variant.statistic,
        report_level=level_name(outcome.label),
        scope=presentation.scope,
        dataset_ids=dataset_ids,
        recipes=recipes,
        n_matrices=outcome.n_matrices,
        n_planned_rhs=outcome.n_planned_rhs,
        reference_selection=reference,
        failure_treatment=recipe.failure_treatment,
        timing_policy=TimingPolicy.SETUP_PER_MATRIX_PLUS_SOLVE_PER_RHS,
        recipe_counts=outcome.recipe_counts,
        aggregation_rule=aggregation_rule,
        recipe_weights=weights,
        solver_contexts=presentation.solver_contexts,
        methods=methods,
        sources=sources,
        interval=_interval(
            variant, outcome, compared_to, {name: stored[name].offline for name in names}
        ),
        setup_sharing=setup_sharing_of(variant.metric, outcome.observations),
        outcome_counts=outcome_counts_of(outcome.observations),
        timing=timing_evidence_of(
            variant.metric, outcome.observations, presentation.solver_contexts
        ),
        excluded_zero_best=_excluded_zero_best(variant, outcome.observations),
    )


def _excluded_zero_best(variant: FigureVariant, observations: pl.DataFrame) -> int:
    """The systems a performance profile leaves out because the best value on them is 0."""
    if variant.statistic is not Statistic.PERFORMANCE_PROFILE:
        return 0
    return performance_series(observations, variant.metric).n_excluded_zero_best


def _source_artifacts(metric: MetricId, artifacts: MethodBenchmarkArtifacts) -> tuple[Path, ...]:
    """The stored artifacts a figure of ``metric`` is computed from.

    Every group figure reads the setup and solve events and the summary; the convergence factor
    also reads the residual histories, so its card cites them.
    """
    events = (artifacts.setup_events, artifacts.solve_attempts, artifacts.summary)
    match metric:
        case MetricId.CONVERGENCE_FACTOR:
            return (*events, artifacts.convergence)
        case (
            MetricId.ITERATIONS
            | MetricId.SOLVE_S
            | MetricId.ONLINE_S
            | MetricId.ONLINE_AMORTIZED_S
            | MetricId.SETUP_S
            | MetricId.TIME_PER_ITERATION_S
        ):
            return events
        case unreachable:
            assert_never(unreachable)


def _interval(
    variant: FigureVariant,
    outcome: GroupReport,
    compared_to: PreconditionerName | None,
    offline: Mapping[PreconditionerName, OfflineStages],
) -> FigureInterval:
    """The interval a variant draws, from the systems of the cohort ``outcome`` reports."""
    observations = outcome.observations
    match variant.statistic:
        case Statistic.BREAKEVEN_FULL:
            return intervals_of_breakeven_full(observations, offline)
        case Statistic.SPEED_RATIO_CDF:
            return intervals_of_speed_ratios(
                observations, drawn_reference(variant, compared_to), variant.metric
            )
        case Statistic.MEAN_OVER_SYSTEMS | Statistic.MEAN_OVER_MATRICES | Statistic.MEAN_AND_MEDIAN:
            return intervals_of_means(observations, variant.metric, variant.population)
        case (
            Statistic.WORKLOAD_SUM
            | Statistic.FULL_COST
            | Statistic.ECDF
            | Statistic.PERFORMANCE_PROFILE
            | Statistic.PAIRED_VALUES
            | Statistic.CUMULATIVE_COST
            | Statistic.RATIO_OF_SUMS
            | Statistic.QUANTILES
            | Statistic.MEAN_PER_MATRIX
        ):
            return NotDrawnByKind()
        case unreachable:
            assert_never(unreachable)
