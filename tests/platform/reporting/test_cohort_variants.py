"""Which figures each report level gets: raw-scale aggregates at one class, scale-free views pooled."""

from __future__ import annotations

from tests.recipe_support import GAUSSIAN, SINE

from neuralls.domain.solver.models.group_outcomes import WorkloadMixtureReport
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.labels import (
    AllMatrixSetsLabel,
    GroupLabel,
    MatrixSetLabel,
    MatrixSetRhsTypeLabel,
)
from neuralls.domain.solver.reporting.cohorts import MixtureCohort
from neuralls.platform.reporting.cohort_variants import (
    MIXTURE_STEM_SUFFIX,
    POOLED,
    WHOLE_GROUP,
    CohortLevel,
    CohortSplit,
    CohortVariant,
    cohort_level,
    cohort_split,
    cohort_variants,
)
from neuralls.platform.reporting.figure_metadata import TableKind
from neuralls.platform.reporting.figure_planning import figure_plans
from neuralls.platform.reporting.figure_recipes import group_recipe
from neuralls.shared.types import DatasetId

_DATASET = DatasetId("ds")


def test_only_a_matrix_set_and_rhs_type_label_is_a_class() -> None:
    labels: tuple[GroupLabel, ...] = (
        MatrixSetRhsTypeLabel(_DATASET, GAUSSIAN),
        MatrixSetLabel(_DATASET, (GAUSSIAN, SINE)),
        MatrixSetLabel(_DATASET, (GAUSSIAN,)),
        AllMatrixSetsLabel((GAUSSIAN, SINE)),
        AllMatrixSetsLabel((GAUSSIAN,)),
    )

    assert [cohort_level(label) for label in labels] == [
        CohortLevel.RECIPE,
        CohortLevel.MATRIX_SET,
        CohortLevel.MATRIX_SET,
        CohortLevel.ALL_MATRIX_SETS,
        CohortLevel.ALL_MATRIX_SETS,
    ]


def test_a_mixture_level_draws_only_scale_free_tables_pooled() -> None:
    mixture = {CohortLevel.MATRIX_SET, CohortLevel.ALL_MATRIX_SETS}

    def expected(table: TableKind, level: CohortLevel) -> tuple[CohortVariant, ...]:
        if level not in mixture:
            return (WHOLE_GROUP,)
        return (POOLED,) if cohort_split(table) is CohortSplit.POOLED_AT_MIXTURE else ()

    assert {
        (table, level): cohort_variants(table, level)
        for table in TableKind
        for level in CohortLevel
    } == {(table, level): expected(table, level) for table in TableKind for level in CohortLevel}


def test_only_per_pair_tables_are_scale_free() -> None:
    assert {
        table for table in TableKind if cohort_split(table) is CohortSplit.POOLED_AT_MIXTURE
    } == {TableKind.SERIES, TableKind.PAIRED, TableKind.SPEED_RATIO}


def test_planning_a_mixture_gives_only_pooled_scale_free_figures(
    two_recipe_mixture_report: WorkloadMixtureReport,
    repeated_timing_presentation: GroupPresentation,
) -> None:
    plans = figure_plans(two_recipe_mixture_report, repeated_timing_presentation, "key", {})

    assert plans
    assert {
        (
            cohort_split(group_recipe(plan.metadata.kind).table),
            plan.metadata.cohort,
            plan.stem.endswith(MIXTURE_STEM_SUFFIX),
        )
        for plan in plans
    } == {(CohortSplit.POOLED_AT_MIXTURE, MixtureCohort(), True)}
