"""Aggregate reporting consumes only completed canonical method workloads."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest

from neuralls.composition.assignments.presentation_preflight import prepare_comparison_presentation
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.composition.comparison.models import CompletedMethodWorkload
from neuralls.composition.comparison.postprocessing import group_reporting
from neuralls.composition.comparison.postprocessing.group_reporting import report_all_levels
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceNotRun,
    ReferenceSelection,
    ReferenceUnavailable,
)
from neuralls.domain.presentation.methods import ExecutedMethod
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.domain.solver.models.benchmark_events import (
    MatrixSetupEvent,
    MeasuredPeakMemory,
    SetupCompleted,
    SolveConverged,
    SystemTag,
)
from neuralls.domain.solver.models.cost import NotApplicable
from neuralls.domain.solver.models.figure_scope import (
    AllDatasetsScope,
    DatasetScope,
    FigureScope,
    RecipeScope,
)
from neuralls.domain.solver.models.group_outcomes import GroupSkippedAllCacheHit
from neuralls.domain.solver.models.group_presentation import GroupPresentation, SolverTimingContext
from neuralls.domain.solver.models.labels import (
    AllMatrixSetsLabel,
    GroupLabel,
    MatrixSetLabel,
    MatrixSetRhsTypeLabel,
    render_group_id,
)
from neuralls.domain.solver.models.plot_style import PreconditionerPlotStyle
from neuralls.domain.solver.reporting.cohorts import mixture_label
from neuralls.platform.config.models.coarsening import AggregationCoarseningConfig
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerType,
)
from neuralls.platform.reporting.figure_text import method_legend
from neuralls.shared.rhs_recipe import RhsRecipe, recipe_key
from neuralls.shared.scientific_description.catalog import REALIZED_LEVELS
from neuralls.shared.scientific_description.policy import NotationPolicy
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
from tests.fakes.fit_data import FakeFitData
from tests.fakes.report_sink import RecordingReportSink
from tests.fakes.split_store import InMemorySplitStore
from tests.measurement_support import attempt_for
from tests.observation_support import observations_of_workloads
from tests.presentation_support import NO_DATASET_READS, PreparedMethodFactory
from tests.realized_support import completed_workload, levels
from tests.recipe_support import ALPHA, BETA, GAUSSIAN, SINE

type CapturedLog = Callable[[str], list[str]]


def test_group_reporting_reduces_completed_workload_events(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    method = PreconditionerName("jacobi")
    tag = SystemTag(DatasetId("ds"), GAUSSIAN, MatrixId(1), 0, SystemId("system"))
    event_id = SetupEventId("jacobi:ds:1")
    workload = CompletedMethodWorkload(
        method=method,
        planned=(tag,),
        setup_events=(
            MatrixSetupEvent(
                event_id,
                tag.dataset,
                tag.matrix_id,
                method,
                1.0,
                (1.0,),
                MeasuredPeakMemory(10),
                SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
                setup_device=ComputeDevice.CPU,
            ),
        ),
        solve_attempts=(
            attempt_for(
                tag,
                method,
                event_id,
                solve_s=2.0,
                outcome=SolveConverged(3, 1e-8),
                peak_memory=MeasuredPeakMemory(20),
            ),
        ),
        diagnostics=(),
        offline_fit=NotApplicable(),
        workload_peak_memory=MeasuredPeakMemory(20),
        config_digest="sha256:" + "0" * 64,
        method_config={"name": "jacobi"},
        data_evidence=NoFitDataEvidence(),
        presentation=ExecutedMethod(prepared_method("jacobi"), ()),
    )
    sink = RecordingReportSink()

    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    assert [outcome.n_planned_rhs for outcome in sink.outcomes] == [1]
    assert all(
        outcome.observations.select("method", "dataset").row(0) == ("jacobi", "ds")
        for outcome in sink.outcomes
    )


def test_group_reporting_propagates_method_plot_styles(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    method = PreconditionerName("identity")
    tag = SystemTag(DatasetId("ds"), GAUSSIAN, MatrixId(1), 0, SystemId("styled"))
    event_id = SetupEventId("identity:ds:1")
    style = PreconditionerPlotStyle(prepared_method("identity"), PreconditionerType.IDENTITY)
    workload = CompletedMethodWorkload(
        method=method,
        planned=(tag,),
        setup_events=(
            MatrixSetupEvent(
                event_id,
                tag.dataset,
                tag.matrix_id,
                method,
                1.0,
                (1.0,),
                MeasuredPeakMemory(10),
                SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
                setup_device=ComputeDevice.CPU,
            ),
        ),
        solve_attempts=(),
        diagnostics=(),
        offline_fit=NotApplicable(),
        workload_peak_memory=MeasuredPeakMemory(10),
        config_digest="sha256:" + "1" * 64,
        method_config={"name": "identity"},
        data_evidence=NoFitDataEvidence(),
        presentation=ExecutedMethod(prepared_method("identity"), ()),
        plot_styles={str(method): style},
    )

    sink = RecordingReportSink()
    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    assert sink.presentations[0].plot_styles[str(method)] == style


@pytest.fixture
def identity_workload(
    prepared_method: PreparedMethodFactory,
) -> Callable[[Sequence[SystemTag]], CompletedMethodWorkload]:
    """An identity workload that set up every matrix of ``tags`` and solved every system."""

    def build(tags: Sequence[SystemTag]) -> CompletedMethodWorkload:
        method = PreconditionerName("identity")
        events = {
            (tag.dataset, tag.matrix_id): MatrixSetupEvent(
                SetupEventId(f"identity:{tag.dataset}:{int(tag.matrix_id)}"),
                tag.dataset,
                tag.matrix_id,
                method,
                0.0,
                (0.0,),
                MeasuredPeakMemory(1),
                SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
                setup_device=ComputeDevice.CPU,
            )
            for tag in tags
        }
        return CompletedMethodWorkload(
            method=method,
            planned=tuple(tags),
            setup_events=tuple(events.values()),
            solve_attempts=tuple(
                attempt_for(
                    tag,
                    method,
                    events[(tag.dataset, tag.matrix_id)].event_id,
                    peak_memory=MeasuredPeakMemory(1),
                )
                for tag in tags
            ),
            diagnostics=(),
            offline_fit=NotApplicable(),
            workload_peak_memory=MeasuredPeakMemory(1),
            config_digest="sha256:" + "2" * 64,
            method_config={"name": "identity"},
            data_evidence=NoFitDataEvidence(),
            presentation=ExecutedMethod(prepared_method("identity"), ()),
        )

    return build


@pytest.fixture
def two_matrix_sets(
    dataset_presentation: DatasetPresentation,
) -> dict[DatasetId, DatasetPresentation]:
    """The presentations of matrix sets ``ds`` and ``ds2``."""
    return {DatasetId("ds"): dataset_presentation, DatasetId("ds2"): dataset_presentation}


_DS, _DS2 = DatasetId("ds"), DatasetId("ds2")


def _short_scope(label: GroupLabel, datasets: dict[DatasetId, DatasetPresentation]) -> FigureScope:
    """The scope a group is presented with: a mixture keeps only its matrix set, or none."""
    match label:
        case MatrixSetRhsTypeLabel(dataset=dataset, recipe=recipe):
            return RecipeScope(datasets[dataset], recipe)
        case MatrixSetLabel(dataset=dataset):
            return DatasetScope(datasets[dataset])
        case AllMatrixSetsLabel():
            return AllDatasetsScope()


_MIX = f"equal-weight mixture of {recipe_key(GAUSSIAN)}, {recipe_key(SINE)}"


@pytest.mark.parametrize(
    ("recipes", "datasets", "labels", "mixture_labels"),
    [
        ((GAUSSIAN,), (_DS,), [MatrixSetRhsTypeLabel(_DS, GAUSSIAN)], []),
        (
            (GAUSSIAN, SINE),
            (_DS,),
            [
                MatrixSetRhsTypeLabel(_DS, GAUSSIAN),
                MatrixSetRhsTypeLabel(_DS, SINE),
                MatrixSetLabel(_DS, (GAUSSIAN, SINE)),
            ],
            [_MIX],
        ),
        (
            (GAUSSIAN,),
            (_DS, _DS2),
            [
                MatrixSetRhsTypeLabel(_DS, GAUSSIAN),
                MatrixSetRhsTypeLabel(_DS2, GAUSSIAN),
                AllMatrixSetsLabel((GAUSSIAN,)),
            ],
            ["pooled over 2 matrix sets"],
        ),
        (
            (GAUSSIAN, SINE),
            (_DS, _DS2),
            [
                MatrixSetRhsTypeLabel(_DS, GAUSSIAN),
                MatrixSetRhsTypeLabel(_DS, SINE),
                MatrixSetRhsTypeLabel(_DS2, GAUSSIAN),
                MatrixSetRhsTypeLabel(_DS2, SINE),
                MatrixSetLabel(_DS, (GAUSSIAN, SINE)),
                MatrixSetLabel(_DS2, (GAUSSIAN, SINE)),
                AllMatrixSetsLabel((GAUSSIAN, SINE)),
            ],
            [_MIX, _MIX, f"{_MIX}; pooled over 2 matrix sets"],
        ),
    ],
    ids=["one class", "two recipes", "two matrix sets", "two of both"],
)
def test_a_mixture_group_is_reported_only_when_it_pools_more_than_a_narrower_group(
    identity_workload: Callable[[Sequence[SystemTag]], CompletedMethodWorkload],
    two_matrix_sets: dict[DatasetId, DatasetPresentation],
    recipes: tuple[RhsRecipe, ...],
    datasets: tuple[DatasetId, ...],
    labels: list[GroupLabel],
    mixture_labels: list[str],
) -> None:
    tags = tuple(
        SystemTag(dataset, recipe, MatrixId(1), ordinal, SystemId(f"{dataset}-{ordinal}"))
        for dataset in datasets
        for ordinal, recipe in enumerate(recipes)
    )
    workload = identity_workload(tags)
    sink = RecordingReportSink()

    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=two_matrix_sets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    assert [outcome.label for outcome in sink.outcomes] == labels
    assert [presentation.scope for presentation in sink.presentations] == [
        _short_scope(label, two_matrix_sets) for label in labels
    ]
    assert [
        mixture_label(
            [recipe_key(recipe) for recipe in outcome.recipe_membership],
            len(outcome.dataset_membership),
        )
        for outcome in sink.outcomes
        if not isinstance(outcome.label, MatrixSetRhsTypeLabel)
    ] == mixture_labels


_IDENTITY = PreconditionerName("identity")
_CONFIGURED = ConfiguredReference(_IDENTITY)
_NOT_RUN = ReferenceUnavailable(_IDENTITY, ReferenceNotRun())


@pytest.mark.parametrize(
    ("per_system", "expected"),
    [
        ((_CONFIGURED, _CONFIGURED), [_CONFIGURED, _CONFIGURED, _CONFIGURED]),
        ((_CONFIGURED, _NOT_RUN), [_CONFIGURED, _NOT_RUN, _NOT_RUN]),
        ((_NOT_RUN, _NOT_RUN), [_NOT_RUN, _NOT_RUN, _NOT_RUN]),
    ],
    ids=["configured-everywhere", "configured-and-unavailable", "unavailable-everywhere"],
)
def test_a_group_with_an_unavailable_reference_system_has_an_unavailable_reference(
    identity_workload: Callable[[Sequence[SystemTag]], CompletedMethodWorkload],
    two_matrix_sets: dict[DatasetId, DatasetPresentation],
    per_system: tuple[ReferenceSelection, ReferenceSelection],
    expected: list[ReferenceSelection],
) -> None:
    """The matrix-set group pools both RHS types, so one unavailable system makes it unavailable."""
    tags = (
        SystemTag(_DS, GAUSSIAN, MatrixId(1), 0, SystemId("gaussian")),
        SystemTag(_DS, SINE, MatrixId(1), 1, SystemId("sine")),
    )
    workload = identity_workload(tags)
    sink = RecordingReportSink()

    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=two_matrix_sets,
        notation=NotationPolicy.default(),
        reference_selection=dict(zip((tag.system_id for tag in tags), per_system, strict=True)),
    )

    assert [outcome.reference_selection for outcome in sink.outcomes] == expected


def test_group_reporting_propagates_actual_solver_timing_context(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    method = PreconditionerName("identity")
    tag = SystemTag(DatasetId("ds"), GAUSSIAN, MatrixId(1), 0, SystemId("context"))
    workload = CompletedMethodWorkload(
        method=method,
        planned=(tag,),
        setup_events=(),
        solve_attempts=(),
        diagnostics=(),
        offline_fit=NotApplicable(),
        workload_peak_memory=MeasuredPeakMemory(1),
        config_digest="sha256:" + "3" * 64,
        method_config={"name": "identity"},
        data_evidence=NoFitDataEvidence(),
        presentation=ExecutedMethod(prepared_method("identity"), ()),
    )
    context = SolverTimingContext(
        rtol=1e-6,
        atol=1e-14,
        max_iterations=20,
        stopping_criterion="residual_norm",
        m_max=5,
        reference_precision_margin=2.0,
        timing_repeats=3,
        timing_warmup=1,
        timing_statistic="median",
        system_scaling=GershgorinScaling(),
        rhs_scaling=RhsScaling.NONE,
    )

    sink = RecordingReportSink()
    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        contexts_by_system={tag.system_id: context},
        reference_selection=NoReferenceConfigured(),
    )

    assert [presentation.solver_contexts for presentation in sink.presentations] == [(context,)]


def test_group_reporting_keeps_aggregation_configuration_in_method_labels(
    dataset_presentation: DatasetPresentation,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    tag = SystemTag(DatasetId("ds"), GAUSSIAN, MatrixId(1), 0, SystemId("amg-labels"))
    configs = [
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.25)),
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.5)),
    ]
    cohort = prepare_comparison_presentation(
        configs,
        {config.name: NoFitData() for config in configs},
        ComparisonScopePresentation(dataset_presentation),
        NO_DATASET_READS,
        InMemorySplitStore(),
        fit_data=FakeFitData(),
    )

    def workload(config: AMGPreconditionerConfig) -> CompletedMethodWorkload:
        method = PreconditionerName(config.name)
        prepared = cohort.method(method)
        return CompletedMethodWorkload(
            method=method,
            planned=(tag,),
            setup_events=(),
            solve_attempts=(),
            diagnostics=(),
            offline_fit=NotApplicable(),
            workload_peak_memory=MeasuredPeakMemory(1),
            config_digest="sha256:" + str(configs.index(config)) * 64,
            method_config={"name": config.name},
            data_evidence=NoFitDataEvidence(),
            presentation=ExecutedMethod(prepared, ()),
            plot_styles={config.name: PreconditionerPlotStyle(prepared, PreconditionerType.AMG)},
        )

    sink = RecordingReportSink()
    workloads = tuple(workload(config) for config in configs)
    report_all_levels(
        workloads,
        sink,
        observations=observations_of_workloads(workloads),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    legend = method_legend(
        {name: method.compact for name, method in sink.presentations[0].methods.items()},
        NotationPolicy.default(),
    )
    assert [legend.label(config.name) for config in configs] == [
        "AMG (L=2, θ=0.25)",
        "AMG (L=2, θ=0.5)",
    ]


def test_a_skipped_group_is_named_by_its_scope_not_its_group_id(
    monkeypatch: pytest.MonkeyPatch,
    group_datasets: dict[DatasetId, DatasetPresentation],
    captured_log: CapturedLog,
) -> None:
    label = MatrixSetRhsTypeLabel(dataset=DatasetId("ds"), recipe=GAUSSIAN)
    skipped = GroupSkippedAllCacheHit(
        group_id=render_group_id(label), label=label, n_planned_rhs=3, n_matrices=1
    )
    monkeypatch.setattr(group_reporting, "classify_level", lambda *args, **kwargs: (skipped,))
    messages = captured_log("WARNING")
    report_all_levels(
        (),
        RecordingReportSink(),
        observations=observations_of_workloads(()),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    assert messages[0] == (
        "Comparison matrix set: Test problem | CG Errors (k=20, N=100) - Gaussian: "
        "no canonical setup events among 3 planned systems."
    )


def test_group_reports_a_realized_fact_shared_by_every_matrix(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    prepared = prepared_method("jacobi")
    sink = RecordingReportSink()

    workload = completed_workload(prepared, {1: 2, 2: 2})
    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    group_method = sink.presentations[0].methods[PreconditionerName("jacobi")]
    assert group_method.invariant_facts == levels(2)
    assert levels(2)[0] in group_method.compact_facts
    assert levels(2)[0] in group_method.detailed_facts


def test_group_does_not_claim_a_realized_fact_that_varies_by_matrix(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    prepared = prepared_method("jacobi")
    workload = completed_workload(prepared, {1: 2, 2: 3})
    sink = RecordingReportSink()

    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    group_method = sink.presentations[0].methods[PreconditionerName("jacobi")]
    assert group_method.invariant_facts == ()
    assert all(fact.key != REALIZED_LEVELS for fact in group_method.compact_facts)
    assert [s.facts for s in workload.presentation.systems] == [levels(2), levels(3)]


def _depth_shown(group: GroupPresentation, method: str) -> list[int]:
    return [
        int(fact.value)
        for fact in group.methods[PreconditionerName(method)].invariant_facts
        if fact.key == REALIZED_LEVELS and isinstance(fact.value, int)
    ]


def test_each_group_states_only_facts_invariant_over_its_own_systems(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    workload = completed_workload(
        prepared_method("jacobi"),
        {1: 2, 2: 3},
        recipe_by_matrix={1: ALPHA, 2: BETA},
    )
    sink = RecordingReportSink()

    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    dataset = group_datasets[DatasetId("ds")]
    by_scope = [(group.scope, _depth_shown(group, "jacobi")) for group in sink.presentations]
    assert by_scope == [
        (RecipeScope(dataset, ALPHA), [2]),
        (RecipeScope(dataset, BETA), [3]),
        (DatasetScope(dataset), []),
    ]


def test_a_group_with_an_unrealized_system_states_no_realized_fact(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    workload = completed_workload(
        prepared_method("jacobi"), {1: 2, 2: 2}, realized_matrices=frozenset({2})
    )
    sink = RecordingReportSink()

    report_all_levels(
        (workload,),
        sink,
        observations=observations_of_workloads((workload,)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    assert all(_depth_shown(group, "jacobi") == [] for group in sink.presentations)


def test_group_lists_only_methods_with_systems_in_that_group(
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    alpha = completed_workload(prepared_method("jacobi_a"), {1: 2}, recipe_by_matrix={1: ALPHA})
    beta = completed_workload(prepared_method("jacobi_b"), {2: 2}, recipe_by_matrix={2: BETA})
    sink = RecordingReportSink()

    report_all_levels(
        (alpha, beta),
        sink,
        observations=observations_of_workloads((alpha, beta)),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        reference_selection=NoReferenceConfigured(),
    )

    dataset = group_datasets[DatasetId("ds")]
    methods_by_scope = {group.scope: set(group.methods) for group in sink.presentations}
    assert methods_by_scope[RecipeScope(dataset, ALPHA)] == {"jacobi_a"}
    assert methods_by_scope[RecipeScope(dataset, BETA)] == {"jacobi_b"}
    assert methods_by_scope[DatasetScope(dataset)] == {"jacobi_a", "jacobi_b"}
