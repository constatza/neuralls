"""Fixtures shared by the platform storage tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import polars as pl
import pytest
from tests.figure_support import JACOBI_RESULT
from tests.measurement_support import attempt_for
from tests.observation_support import (
    AMG,
    JACOBI,
    NEVER,
    PLANNED,
    RHS_PER_MATRIX,
    SECOND_RECIPE_MATRICES,
    solved_row,
    synthetic_observations,
    unbalanced_events,
    unconverged_row,
    with_second_recipe,
)
from tests.presentation_support import PreparedMethodFactory
from tests.recipe_support import GAUSSIAN, SINE

from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    canonical_method_config,
)
from neuralls.domain.benchmarking.selection import ConfiguredReference
from neuralls.domain.presentation.fact_columns import MethodFactTable
from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    ExecutedMethod,
    StandaloneMethodPresentation,
    qualify_method,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.benchmark_events import (
    MatrixSetupEvent,
    MeasuredPeakMemory,
    SetupCompleted,
    SolveConverged,
    SystemTag,
    UnknownPeakMemory,
)
from neuralls.domain.solver.models.convergence import ConvergenceSummary
from neuralls.domain.solver.models.cost import InlineFitStage, NotApplicable
from neuralls.domain.solver.models.figure_scope import FigureScope, RecipeScope
from neuralls.domain.solver.models.group_outcomes import (
    RecipeProfileReport,
    WorkloadMixtureReport,
)
from neuralls.domain.solver.models.group_presentation import GroupPresentation, SolverTimingContext
from neuralls.domain.solver.models.labels import (
    MatrixSetLabel,
    MatrixSetRhsTypeLabel,
    render_group_id,
)
from neuralls.domain.solver.models.split_record import (
    DatasetSplitRecord,
    MatrixDisjoint,
    SingleMatrixShared,
)
from neuralls.domain.solver.models.statistics import IterationStats
from neuralls.domain.solver.models.workload import CompleteWorkloadSummary, MethodWorkloadSummary
from neuralls.domain.solver.reporting.aggregation import summarize_method_workload
from neuralls.domain.solver.reporting.cohorts import WholeGroup
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.observations import Outcome, observations_of_methods
from neuralls.domain.solver.reporting.report_levels import ReportLevelName
from neuralls.domain.solver.reporting.summary import Population
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.reporting.figure_evidence import (
    MethodOutcomeCounts,
    NotDrawnByKind,
    SetupSharedOverRhs,
    TimingEvidence,
    TimingRepeats,
)
from neuralls.platform.reporting.figure_metadata import (
    FailureTreatment,
    FigureKind,
    FigureMethod,
    FigureSource,
    GroupAggregationRule,
    GroupFigureMetadata,
    MethodAggregationRule,
    MethodFigureMetadata,
    Statistic,
    TimingPolicy,
)
from neuralls.platform.reporting.table_identity import (
    GroupIdentity,
    group_identity,
    method_fact_columns,
)
from neuralls.shared.rhs_recipe import SinusoidalRecipe
from neuralls.shared.scientific_description.catalog import RANK, THRESHOLD, make_fact
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling
from neuralls.shared.types import (
    ComputeDevice,
    DatasetId,
    MatrixId,
    NoFitDataEvidence,
    PreconditionerName,
    SetupEventId,
    SystemId,
)

NO_FIT: InlineFitStage = NotApplicable()
"""The fit of a method with nothing to fit."""


@pytest.fixture
def method_workload(
    prepared_method: PreparedMethodFactory,
) -> Callable[..., CompletedMethodWorkload]:
    """A complete one-system workload for a preconditioner (a bare type is standard)."""

    def build(
        kind: PreconditionerType | PreconditionerConfig,
        *,
        fit: InlineFitStage = NO_FIT,
    ) -> CompletedMethodWorkload:
        config = (
            StandardPreconditionerConfig(type=kind)
            if isinstance(kind, PreconditionerType)
            else kind
        )
        method = PreconditionerName(config.name)
        tag = SystemTag(DatasetId("ds"), GAUSSIAN, MatrixId(0), 0, SystemId("ds-0-0"))
        setup = MatrixSetupEvent(
            SetupEventId(f"{method}-setup"),
            tag.dataset,
            tag.matrix_id,
            method,
            1.0,
            (1.0,),
            MeasuredPeakMemory(1),
            SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
            setup_device=ComputeDevice.CPU,
            n_dofs=4,
        )
        attempt = attempt_for(
            tag,
            method,
            setup.event_id,
            solve_s=2.0,
            outcome=SolveConverged(2, 1e-8),
            peak_memory=MeasuredPeakMemory(1),
        )
        return CompletedMethodWorkload(
            method=method,
            planned=(tag,),
            setup_events=(setup,),
            solve_attempts=(attempt,),
            diagnostics=(),
            offline_fit=fit,
            workload_peak_memory=MeasuredPeakMemory(2),
            config_digest="sha256:" + "a" * 64,
            method_config=canonical_method_config(config),
            data_evidence=NoFitDataEvidence(),
            presentation=ExecutedMethod(prepared_method(str(method)), ()),
        )

    return build


CONTEXT = SolverTimingContext(
    rtol=1e-6,
    atol=1e-14,
    max_iterations=100,
    m_max=5,
    reference_precision_margin=2.0,
    timing_repeats=3,
    timing_warmup=1,
    timing_statistic="median",
    system_scaling=GershgorinScaling(),
    rhs_scaling=RhsScaling.NONE,
)


@pytest.fixture
def figure_method(prepared_method: PreparedMethodFactory) -> FigureMethod:
    return FigureMethod(
        PreconditionerName("jacobi"),
        prepared_method("jacobi").detailed,
        "sha256:" + "a" * 64,
    )


@pytest.fixture
def metadata_of(
    figure_method: FigureMethod,
) -> Callable[[FigureScope], GroupFigureMetadata]:
    def build(scope: FigureScope) -> GroupFigureMetadata:
        return GroupFigureMetadata(
            cohort=WholeGroup(),
            kind=FigureKind.PERFORMANCE_PROFILE,
            metric_definition="amortized online seconds",
            metric=MetricId.ONLINE_AMORTIZED_S,
            population=Population.OWN,
            statistic=Statistic.PERFORMANCE_PROFILE,
            report_level=ReportLevelName.MATRIX_SET_RHS_TYPE,
            scope=scope,
            dataset_ids=(DatasetId("Dataset X"),),
            recipes=(SinusoidalRecipe(omega=6.28319),),
            n_matrices=1,
            n_planned_rhs=4,
            reference_selection=ConfiguredReference(PreconditionerName("jacobi")),
            failure_treatment=FailureTreatment.CENSORED,
            timing_policy=TimingPolicy.SETUP_PER_MATRIX_PLUS_SOLVE_PER_RHS,
            methods=(figure_method,),
            sources=(
                FigureSource(
                    PreconditionerName("jacobi"),
                    JACOBI_RESULT,
                    ("setup_events.parquet", "summary.toml"),
                ),
            ),
            recipe_counts=(4,),
            aggregation_rule=GroupAggregationRule.PER_PLANNED_SYSTEM,
            recipe_weights=(1.0,),
            solver_contexts=(CONTEXT,),
            interval=NotDrawnByKind(),
            setup_sharing=SetupSharedOverRhs((4,)),
            outcome_counts=(
                MethodOutcomeCounts(
                    PreconditionerName("jacobi"),
                    {outcome: 4 if outcome is Outcome.CONVERGED else 0 for outcome in Outcome},
                ),
            ),
            timing=TimingEvidence((), TimingRepeats.REPEATED),
            excluded_zero_best=0,
        )

    return build


@pytest.fixture
def method_metadata_of(
    figure_method: FigureMethod,
) -> Callable[[FigureScope], MethodFigureMetadata]:
    def build(scope: FigureScope) -> MethodFigureMetadata:
        return MethodFigureMetadata(
            kind=FigureKind.RESIDUAL_HISTORY,
            metric_definition="relative residual by iteration",
            report_level=ReportLevelName.SYSTEM,
            scope=scope,
            dataset_ids=(DatasetId("Dataset X"),),
            recipes=(SinusoidalRecipe(omega=6.28319),),
            n_matrices=1,
            n_planned_rhs=1,
            reference_selection=ConfiguredReference(PreconditionerName("jacobi")),
            timing_policy=TimingPolicy.DIAGNOSTIC_EXCLUDED_FROM_ONLINE,
            methods=(figure_method,),
            sources=(
                FigureSource(PreconditionerName("jacobi"), JACOBI_RESULT, ("convergence.parquet",)),
            ),
            recipe_counts=(1,),
            aggregation_rule=MethodAggregationRule.PER_METHOD_ON_SYSTEM,
            recipe_weights=(1.0,),
            solver_contexts=(CONTEXT,),
        )

    return build


AMG_TIMING_SPREAD = 0.25
"""The relative spread of the timing repeats of every ``amg`` solve in ``report_observations``."""


@pytest.fixture(scope="module")
def report_observations() -> pl.DataFrame:
    """The unbalanced three-method workload; ``amg`` solves carry a spread of repeated timings.

    The ``amg`` setup of matrix 1 and its solve of ``m1-0`` had diverging repeats.
    """
    frames = {method: events.frames() for method, events in unbalanced_events().items()}
    amg = pl.col("method") == "amg"
    return observations_of_methods(frames).with_columns(
        timing_spread=pl.when(amg).then(AMG_TIMING_SPREAD).otherwise(pl.col("timing_spread")),
        setup_repeat_status=pl.when(amg & (pl.col("matrix_id") == 1))
        .then(pl.lit("diverged"))
        .otherwise(pl.col("setup_repeat_status")),
        solve_repeat_status=pl.when(amg & (pl.col("system_id") == "m1-0"))
        .then(pl.lit("diverged"))
        .otherwise(pl.col("solve_repeat_status")),
    )


@pytest.fixture(scope="module")
def workload_summaries() -> tuple[MethodWorkloadSummary, ...]:
    """The workload totals of the three methods of ``report_observations``."""
    return tuple(
        summarize_method_workload(
            events.method,
            PLANNED,
            events.setup_events,
            events.solve_attempts,
            MeasuredPeakMemory(1),
        )
        for events in unbalanced_events().values()
    )


@pytest.fixture(scope="module")
def configured_methods(
    dataset_presentation: DatasetPresentation,
) -> dict[PreconditionerName, ConfiguredMethodPresentation]:
    """The report workload's methods: Jacobi, an AMG and a POD fit on truncated-CG errors."""
    return {
        PreconditionerName("jacobi"): StandaloneMethodPresentation(ScientificDescription("Jacobi")),
        PreconditionerName("amg"): StandaloneMethodPresentation(
            ScientificDescription("SA", facts=(make_fact(THRESHOLD, 0.25),))
        ),
        PreconditionerName("broken"): qualify_method(
            ScientificDescription("POD", facts=(make_fact(RANK, 100),)),
            dataset_presentation,
            fit_rows=80,
        ),
    }


@pytest.fixture(scope="module")
def method_facts(
    configured_methods: dict[PreconditionerName, ConfiguredMethodPresentation],
) -> MethodFactTable:
    """The fact columns of the report workload's methods."""
    return method_fact_columns(configured_methods)


@pytest.fixture(scope="module")
def profile_identity(
    profile_report: RecipeProfileReport,
    configured_methods: dict[PreconditionerName, ConfiguredMethodPresentation],
) -> GroupIdentity:
    """The identity every table of ``profile_report`` is stored with."""
    return group_identity(profile_report.label, configured_methods, profile_report.observations)


@pytest.fixture(scope="module")
def profile_report(
    report_observations: pl.DataFrame, workload_summaries: tuple[MethodWorkloadSummary, ...]
) -> RecipeProfileReport:
    """One recipe over four matrices, compared against the configured reference ``jacobi``."""
    label = MatrixSetRhsTypeLabel(dataset=DatasetId("ds"), recipe=GAUSSIAN)
    return RecipeProfileReport(
        group_id=render_group_id(label),
        label=label,
        n_matrices=4,
        n_planned_rhs=len(PLANNED),
        observations=report_observations,
        summaries=workload_summaries,
        reference_selection=ConfiguredReference(PreconditionerName("jacobi")),
        recipe_membership=(GAUSSIAN,),
    )


@pytest.fixture(scope="module")
def mixture_report(
    profile_report: RecipeProfileReport,
) -> WorkloadMixtureReport:
    """The same workload pooled as a mixture of one named recipe."""
    return WorkloadMixtureReport(
        group_id=profile_report.group_id,
        label=MatrixSetLabel(DatasetId("ds"), (GAUSSIAN,)),
        n_matrices=profile_report.n_matrices,
        n_planned_rhs=profile_report.n_planned_rhs,
        observations=profile_report.observations,
        summaries=profile_report.summaries,
        reference_selection=profile_report.reference_selection,
        recipe_membership=(GAUSSIAN,),
        dataset_membership=(DatasetId("ds"),),
        recipe_counts=(profile_report.n_planned_rhs,),
    )


@pytest.fixture(scope="module")
def two_recipe_mixture_report(mixture_report: WorkloadMixtureReport) -> WorkloadMixtureReport:
    """The same workload as a matrix-set mixture of two recipes: matrices 3 and 4 use ``SINE``."""
    second = sum(RHS_PER_MATRIX[matrix] for matrix in SECOND_RECIPE_MATRICES)
    return replace(
        mixture_report,
        label=MatrixSetLabel(DatasetId("ds"), (GAUSSIAN, SINE)),
        observations=with_second_recipe(mixture_report.observations),
        recipe_membership=(GAUSSIAN, SINE),
        recipe_counts=(len(PLANNED) - second, second),
    )


@pytest.fixture(scope="module")
def repeated_timing_presentation(dataset_presentation: DatasetPresentation) -> GroupPresentation:
    """A group presentation whose systems were each timed three times."""
    return GroupPresentation(
        scope=RecipeScope(dataset_presentation, GAUSSIAN),
        plot_styles={},
        methods={},
        solver_contexts=(CONTEXT,),
    )


@pytest.fixture(scope="module")
def single_timing_presentation(
    repeated_timing_presentation: GroupPresentation,
) -> GroupPresentation:
    """A group presentation whose systems were each timed once."""
    return replace(
        repeated_timing_presentation, solver_contexts=(replace(CONTEXT, timing_repeats=1),)
    )


SPLIT_DIGEST = "sha256:" + "b" * 64


@pytest.fixture
def split_records() -> tuple[DatasetSplitRecord, ...]:
    return (
        DatasetSplitRecord(
            DatasetId("single"),
            SPLIT_DIGEST,
            8,
            1,
            1,
            (MatrixId(0),),
            (MatrixId(0),),
            SingleMatrixShared(MatrixId(0)),
        ),
        DatasetSplitRecord(
            DatasetId("many"),
            SPLIT_DIGEST,
            8,
            0,
            2,
            (MatrixId(0), MatrixId(1)),
            (MatrixId(2),),
            MatrixDisjoint(),
        ),
    )


@pytest.fixture
def group_observations() -> pl.DataFrame:
    """Four systems on two matrices (7 holds s0 and s1, 8 holds s2 and s3).

    ``amg`` and ``jacobi`` solve the first three, ``never`` none. The online time of a solved
    system is its solve time plus 0.5.
    """
    matrix_of = {"s0": 7, "s1": 7, "s2": 8, "s3": 8}
    solved = {
        AMG: {"s0": (5, 1.0), "s1": (6, 2.0), "s2": (7, 4.0)},
        JACOBI: {"s0": (50, 2.0), "s1": (60, 2.5), "s2": (70, 9.0)},
        NEVER: {},
    }
    rows = []
    for method, solves in solved.items():
        for system, matrix in matrix_of.items():
            if system in solves:
                iterations, solve_s = solves[system]
                rows.append(
                    solved_row(
                        method, system, matrix, solve_s, iterations, online_seconds=solve_s + 0.5
                    )
                )
            else:
                rows.append(unconverged_row(method, system, matrix))
    return synthetic_observations(rows)


@pytest.fixture
def group(group_observations: pl.DataFrame) -> RecipeProfileReport:
    label = MatrixSetRhsTypeLabel(dataset=DatasetId("ds"), recipe=GAUSSIAN)
    return RecipeProfileReport(
        group_id=render_group_id(label),
        label=label,
        n_matrices=2,
        n_planned_rhs=4,
        observations=group_observations,
        convergence={
            PreconditionerName("amg"): ConvergenceSummary(
                n_planned_rhs=4,
                n_attempted_rhs=4,
                n_converged=3,
                iterations=IterationStats(mean=6.0, median=6.0, std=1.0),
            ),
            PreconditionerName("never"): ConvergenceSummary(
                n_planned_rhs=4,
                n_attempted_rhs=4,
                n_converged=0,
            ),
        },
        summaries=(
            CompleteWorkloadSummary(
                method=PreconditionerName("amg"),
                n_planned_rhs=4,
                n_attempted_rhs=4,
                n_converged=3,
                workload_setup_s=2.0,
                workload_setup_amortized_s=2.0,
                workload_solve_s=7.0,
                workload_failed_solve_s=1.0,
                workload_online_s=9.0,
                workload_online_amortized_s=9.0,
                workload_peak_memory=UnknownPeakMemory(),
            ),
        ),
        reference_selection=ConfiguredReference(PreconditionerName("amg")),
        recipe_membership=(GAUSSIAN,),
    )
