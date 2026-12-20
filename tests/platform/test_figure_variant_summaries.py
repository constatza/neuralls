"""Planning a report group yields one summary frame per figure variant, in its table's schema.

A figure draws, and its sibling table stores, the same frame, so the frame is computed once per
variant while planning.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from tests.figure_support import GROUP_VARIANTS, no_offline_cost
from tests.provenance_support import UNSCALED_CONTEXT
from tests.recipe_support import ALPHA, BETA, GAUSSIAN

from neuralls.domain.benchmarking.cost_curves import break_even_curves
from neuralls.domain.benchmarking.paired import (
    paired_systems,
    speed_ratio_summary,
)
from neuralls.domain.benchmarking.profiles import ecdf_series, performance_series
from neuralls.domain.benchmarking.selection import NoReferenceConfigured
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.figure_scope import AllDatasetsScope, RecipeScope
from neuralls.domain.solver.models.group_outcomes import (
    RecipeProfileReport,
    WorkloadMixtureReport,
)
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.labels import AllMatrixSetsLabel
from neuralls.domain.solver.reporting.cohorts import (
    COHORT_COLUMN,
    MixtureCohort,
    by_cohort,
)
from neuralls.domain.solver.reporting.matrix_breakdown import matrix_breakdown
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.summary import (
    RATIO_OF_SUMS_SCHEMA,
    SUMMARY_SCHEMA,
    Population,
    summarize,
    time_per_iteration_summary,
)
from neuralls.platform.reporting import figure_planning
from neuralls.platform.reporting.cohort_variants import CohortSplit, cohort_split
from neuralls.platform.reporting.figure_metadata import (
    GROUP_FIGURE_KINDS,
    TABLE_SCHEMAS,
    FailureTreatment,
    FigureKind,
    TableKind,
)
from neuralls.platform.reporting.figure_planning import figure_plans
from neuralls.platform.reporting.figure_recipes import (
    FigureVariant,
    group_recipe,
    history_variant,
)
from neuralls.platform.reporting.figure_summaries import figure_summaries
from neuralls.platform.reporting.figure_table import (
    build_full_cost_breakdown_table,
    build_group_table,
)
from neuralls.shared.rhs_recipe import recipe_key
from neuralls.shared.types import DatasetId, GroupId, PreconditionerName

JACOBI = PreconditionerName("jacobi")


def _recipe_summaries(
    report: RecipeProfileReport, metric: MetricId, population: Population = Population.OWN
) -> pl.DataFrame:
    return by_cohort(
        report.observations,
        lambda observations: summarize(observations, metric, population),
        schema=SUMMARY_SCHEMA,
    )


type SummaryOf = Callable[[RecipeProfileReport], pl.DataFrame]


_PROFILE_VARIANTS = [(recipe.kind, variant) for recipe, variant in GROUP_VARIANTS]
_MIXTURE_VARIANTS = [
    (kind, variant)
    for kind, variant in _PROFILE_VARIANTS
    if cohort_split(group_recipe(kind).table) is CohortSplit.POOLED_AT_MIXTURE
]
_PROFILE_STEMS = {variant.stem for _, variant in _PROFILE_VARIANTS}
_MIXTURE_STEMS = {variant.stem for _, variant in _MIXTURE_VARIANTS}

_TIMES = (
    ("solve", MetricId.SOLVE_S),
    ("online", MetricId.ONLINE_S),
    ("online_amortized", MetricId.ONLINE_AMORTIZED_S),
)
_ONLINE_TIMES = _TIMES[1:]

_EXPECTED_SUMMARY: dict[str, SummaryOf] = {
    **{
        f"paired_{word}_scatter": (
            lambda report, metric=metric: paired_systems(report.observations, JACOBI, metric)
        )
        for word, metric in _ONLINE_TIMES
    },
    **{
        f"speed_ratio_{word}_cdf": (
            lambda report, metric=metric: speed_ratio_summary(report.observations, JACOBI, metric)
        )
        for word, metric in _ONLINE_TIMES
    },
    **{
        stem: lambda report: build_group_table(report.summaries)
        for stem in (
            "workload_solve_bars",
            "workload_online_bars",
            "workload_online_amortized_bars",
        )
    },
    "full_cost_breakdown": lambda report: build_full_cost_breakdown_table(
        report.summaries, no_offline_cost(report)
    ),
    "ecdf_iterations": lambda report: ecdf_series(report.observations, MetricId.ITERATIONS).frame,
    **{
        f"ecdf_{word}": lambda report, metric=metric: ecdf_series(report.observations, metric).frame
        for word, metric in _TIMES
    },
    **{
        f"performance_profile_{word}": (
            lambda report, metric=metric: performance_series(report.observations, metric).frame
        )
        for word, metric in _TIMES
    },
    "breakeven_online_amortized": lambda report: break_even_curves(report.observations, JACOBI),
    "convergence_factor": lambda report: _recipe_summaries(report, MetricId.CONVERGENCE_FACTOR),
    "iteration_means": lambda report: _recipe_summaries(report, MetricId.ITERATIONS),
    "setup_means": lambda report: _recipe_summaries(report, MetricId.SETUP_S),
    **{
        f"time_means_{word}_{population}": (
            lambda report, metric=metric, population=population: _recipe_summaries(
                report, metric, population
            )
        )
        for word, metric in _TIMES
        for population in Population
    },
    "time_per_iteration": lambda report: by_cohort(
        report.observations,
        lambda observations: time_per_iteration_summary(observations, Population.OWN),
        schema=RATIO_OF_SUMS_SCHEMA,
    ),
    "iteration_distribution": lambda report: _recipe_summaries(report, MetricId.ITERATIONS),
    **{
        f"time_distribution_{word}": lambda report, metric=metric: _recipe_summaries(report, metric)
        for word, metric in _TIMES
    },
    "matrix_heatmap_iterations": lambda report: matrix_breakdown(
        report.observations, MetricId.ITERATIONS
    ),
}
"""The frame each variant stores, from the domain statistics."""


def test_every_variant_has_its_own_file_stem() -> None:
    group = [variant.stem for _, variant in _PROFILE_VARIANTS]
    history = [history_variant(kind).stem for kind in set(FigureKind) - GROUP_FIGURE_KINDS]
    stems = [*group, *history]

    assert len(stems) == len(set(stems))


def test_a_profile_report_plans_a_summary_frame_for_every_variant(
    profile_report: RecipeProfileReport,
) -> None:
    summaries = figure_summaries(profile_report, no_offline_cost(profile_report))

    assert set(summaries) == _PROFILE_STEMS


def test_a_mixture_report_plans_summary_frames_only_for_the_variants_it_draws(
    mixture_report: WorkloadMixtureReport,
) -> None:
    summaries = figure_summaries(mixture_report, no_offline_cost(mixture_report))

    assert set(summaries) == _MIXTURE_STEMS


@pytest.mark.parametrize(
    ("kind", "variant"),
    [pytest.param(kind, variant, id=variant.stem) for kind, variant in _PROFILE_VARIANTS],
)
def test_a_variant_summary_has_the_schema_of_its_recipes_table_kind(
    profile_report: RecipeProfileReport, kind: FigureKind, variant: FigureVariant
) -> None:
    summary = figure_summaries(profile_report, no_offline_cost(profile_report))[variant.stem]

    assert dict(summary.schema) == TABLE_SCHEMAS[group_recipe(kind).table]


@pytest.mark.parametrize("stem", sorted(_EXPECTED_SUMMARY))
def test_a_variant_summary_is_the_domain_statistic_its_figure_draws(
    profile_report: RecipeProfileReport, stem: str
) -> None:
    summary = figure_summaries(profile_report, no_offline_cost(profile_report))[stem]

    assert_frame_equal(summary, _EXPECTED_SUMMARY[stem](profile_report))


def test_a_recipe_reports_cohort_table_holds_its_one_recipe(
    profile_report: RecipeProfileReport,
) -> None:
    table = figure_summaries(profile_report, no_offline_cost(profile_report))["iteration_means"]

    assert table[COHORT_COLUMN].unique().to_list() == [recipe_key(GAUSSIAN)]


def test_a_report_without_a_reference_summarizes_and_plans_no_figure_that_compares_against_one(
    profile_report: RecipeProfileReport, repeated_timing_presentation: GroupPresentation
) -> None:
    unreferenced = replace(profile_report, reference_selection=NoReferenceConfigured())
    referenced_stems = {
        "paired_online_scatter",
        "paired_online_amortized_scatter",
        "speed_ratio_online_cdf",
        "speed_ratio_online_amortized_cdf",
        "breakeven_online_amortized",
    }

    plans = figure_planning.figure_plans(unreferenced, repeated_timing_presentation, "key", {})

    assert set(figure_summaries(unreferenced, no_offline_cost(unreferenced))) == (
        _PROFILE_STEMS - referenced_stems
    )
    assert [plan.stem for plan in plans] == [
        variant.figure_stem("key")
        for _, variant in _PROFILE_VARIANTS
        if variant.stem not in referenced_stems
    ]


@pytest.mark.parametrize(
    ("kinds", "table"),
    [
        ((FigureKind.SOLVE_TIME, FigureKind.ONLINE_TIME), TableKind.WORKLOAD),
        (
            (FigureKind.ECDF_ITERATIONS, FigureKind.ECDF_TIME, FigureKind.PERFORMANCE_PROFILE),
            TableKind.SERIES,
        ),
        ((FigureKind.SPEED_RATIO,), TableKind.SPEED_RATIO),
        ((FigureKind.BREAKEVEN,), TableKind.COST_CURVES),
        (
            (
                FigureKind.ITERATION_MEANS,
                FigureKind.TIME_MEANS,
                FigureKind.SETUP_MEANS,
                FigureKind.ITERATION_DISTRIBUTION,
                FigureKind.TIME_DISTRIBUTION,
            ),
            TableKind.COHORT_SUMMARY,
        ),
        ((FigureKind.MATRIX_HEATMAP,), TableKind.MATRIX_BREAKDOWN),
        ((FigureKind.TIME_PER_ITERATION,), TableKind.COHORT_RATIO_OF_SUMS),
    ],
    ids=[
        "workload-bars",
        "profiles-and-ecdfs",
        "speed-ratio",
        "break-even",
        "means-and-distributions",
        "matrix-heatmap",
        "time-per-iteration",
    ],
)
def test_a_figure_kind_writes_its_recipes_table(
    kinds: tuple[FigureKind, ...], table: TableKind
) -> None:
    assert {group_recipe(kind).table for kind in kinds} == {table}


def test_mixture_figure_plans_use_literal_population_and_metric_semantics(
    group: RecipeProfileReport,
) -> None:
    mixture = WorkloadMixtureReport(
        group_id=GroupId("all"),
        label=AllMatrixSetsLabel((ALPHA, BETA)),
        n_matrices=3,
        n_planned_rhs=4,
        observations=group.observations,
        convergence=group.convergence,
        summaries=group.summaries,
        reference_selection=group.reference_selection,
        recipe_membership=(ALPHA, BETA),
        dataset_membership=(DatasetId("first"), DatasetId("second")),
        recipe_counts=(1, 3),
    )
    context = UNSCALED_CONTEXT
    presentation = GroupPresentation(
        scope=AllDatasetsScope(),
        plot_styles={},
        methods={},
        solver_contexts=(context,),
    )

    plans = figure_plans(mixture, presentation, "all", {})
    online = next(plan for plan in plans if plan.stem.startswith("ecdf_online_amortized"))

    assert online.metadata.dataset_ids == ("first", "second")
    assert online.metadata.recipes == (ALPHA, BETA)
    assert online.metadata.recipe_counts == (1, 3)
    assert online.metadata.recipe_weights == (0.25, 0.75)
    assert online.metadata.cohort == MixtureCohort()
    assert online.metadata.metric is MetricId.ONLINE_AMORTIZED_S
    assert online.metadata.failure_treatment is FailureTreatment.CENSORED
    assert online.metadata.solver_contexts == (context,)


def test_figure_plans_name_solve_and_online_ecdfs_by_metric(
    group: RecipeProfileReport, dataset_presentation: DatasetPresentation
) -> None:
    """ECDF titles describe the timing metric being plotted."""
    presentation = GroupPresentation(
        scope=RecipeScope(dataset_presentation, GAUSSIAN), plot_styles={}, methods={}
    )
    plans = figure_plans(group, presentation, "matrix_set_rhs_ds_gaussian", {})

    solve = next(
        plan
        for plan in plans
        if plan.metadata.kind.value == "ecdf_time" and plan.metadata.metric is MetricId.SOLVE_S
    )
    online = next(
        plan
        for plan in plans
        if plan.metadata.kind.value == "ecdf_time"
        and plan.metadata.metric is MetricId.ONLINE_AMORTIZED_S
    )

    scope = RecipeScope(dataset_presentation, GAUSSIAN)
    assert (solve.title, solve.metadata.scope) == ("Solve-only Time per Pair", scope)
    assert (online.title, online.metadata.scope) == ("Amortized Online Time per Pair", scope)


def test_paired_scatter_manifest_describes_axis_censored_pairs(
    group: RecipeProfileReport, dataset_presentation: DatasetPresentation
) -> None:
    """Paired scatter metadata covers asymmetric failures, unlike ratio CDFs."""
    presentation = GroupPresentation(
        scope=RecipeScope(dataset_presentation, GAUSSIAN), plot_styles={}, methods={}
    )
    plans = figure_plans(group, presentation, "matrix_set_rhs_ds_gaussian", {})
    paired = next(plan for plan in plans if plan.metadata.kind.value == "paired_time")
    ratio = next(plan for plan in plans if plan.metadata.kind.value == "speed_ratio")

    assert paired.metadata.failure_treatment is FailureTreatment.CENSORED
    assert ratio.metadata.failure_treatment is FailureTreatment.OMITTED
    assert ratio.metadata.metric_definition != paired.metadata.metric_definition
