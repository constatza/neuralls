"""`FileReportSink`: counts, ratios, figures and cards written into a report directory."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import polars as pl
import pytest
from tests.environment_support import MEASURED_AT, SESSION_MACHINE
from tests.platform.conftest import NO_FIT
from tests.provenance_support import UNSCALED_CONTEXT
from tests.recipe_support import GAUSSIAN, SINE

from neuralls.domain.benchmarking.selection import NoReferenceConfigured
from neuralls.domain.presentation.methods import ExecutedMethod, PreparedComparisonPresentation
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.domain.solver.models.benchmark_events import SystemTag, UnknownPeakMemory
from neuralls.domain.solver.models.cost import NotApplicable, Unavailable
from neuralls.domain.solver.models.figure_scope import (
    RecipeScope,
    SystemScope,
)
from neuralls.domain.solver.models.group_outcomes import (
    GroupAggregated,
    RecipeProfileReport,
    WorkloadMixtureReport,
)
from neuralls.domain.solver.models.group_presentation import (
    GroupMethodPresentation,
    GroupPresentation,
)
from neuralls.domain.solver.models.labels import MatrixSetLabel
from neuralls.domain.solver.models.plot_style import PreconditionerPlotStyle
from neuralls.domain.solver.models.report_scope import (
    MatrixSet,
    ReportScope,
    System,
    scope_of_label,
)
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.domain.solver.reporting.event_frames import (
    CONVERGENCE_SCHEMA,
    SETUP_EVENT_SCHEMA,
    SOLVE_ATTEMPT_SCHEMA,
)
from neuralls.domain.solver.reporting.report_levels import ReportLevelName
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    parse_preconditioner_config,
)
from neuralls.platform.reporting import group_plots, open_report
from neuralls.platform.reporting.figure_card import card_name
from neuralls.platform.reporting.figure_formats import FigureTarget, figure_files
from neuralls.platform.reporting.figure_index import (
    FIGURE_INDEX_FILE,
    IncompleteFigureRecordsError,
)
from neuralls.platform.reporting.figure_metadata import (
    FigureKind,
    FigureMethod,
    FigurePlan,
    FigureSource,
    MethodAggregationRule,
    MethodFigureMetadata,
    StagedFigure,
    TableKind,
    TimingPolicy,
)
from neuralls.platform.reporting.figure_recipes import group_recipe
from neuralls.platform.reporting.figure_records import DuplicateFigureNameError
from neuralls.platform.reporting.group_drawers import FigureData
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.methods_file import (
    METHODS_FILE,
    ListedCompleted,
    ListedFailed,
    ListedMissing,
    MethodsFile,
    read_methods_file,
)
from neuralls.platform.reporting.metrics_file import METRICS_FILE
from neuralls.platform.reporting.open_report import (
    ScopeKeyCollisionError,
    UnknownStoredMethodError,
    scope_run_name,
)
from neuralls.platform.reporting.report_layout import (
    GROUP_REPORT_DIR,
    METHOD_FIGURE_DIR,
    SYSTEM_DIR,
    scope_directory,
)
from neuralls.platform.reporting.report_metrics import method_metric_key
from neuralls.platform.reporting.report_sink import FileReportSink
from neuralls.platform.reporting.result_directory import ResultSource
from neuralls.platform.reporting.run_names_file import RUN_NAMES_FILE, RunNames, read_run_names
from neuralls.platform.reporting.split_records import SPLITS_FILE, encode_split_records
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    ReadCompleted,
    ReadFailed,
    ReadOutcome,
    ResultMissing,
    StoredMethod,
    WorkloadTotals,
)
from neuralls.platform.storage.facts_codec import encode_method_presentation
from neuralls.platform.tracking.run_names import render_method_label, render_session_title
from neuralls.shared.runtime_environment import (
    CleanRevision,
    RuntimeEnvironment,
    Unreported,
    encode_machine,
)
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName, SystemId
from neuralls.shared.workflow_failures import (
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
)

METHOD_NAMES = ("amg", "jacobi", "never")
REVISION = CleanRevision("a" * 40)
DATASET = DatasetId("ds")
DEFAULT_STYLE = FigureStyleConfig()


def _touch(target: FigureTarget) -> FigureTarget:
    """Leave an empty file for each format, as the recorder places what it is handed."""
    for path in target.paths:
        path.touch()
    return target


def _result_path(name: str) -> PurePosixPath:
    return PurePosixPath("results", "case", "config", name)


def _result_digest(name: str) -> str:
    return f"sha256:{name.encode().hex():0<64}"


@pytest.fixture
def stored_methods(
    prepared_cohort: Callable[..., PreparedComparisonPresentation],
) -> tuple[StoredMethod, ...]:
    """A stored result for each method of the group presentation."""
    cohort = prepared_cohort(*METHOD_NAMES)
    tag = SystemTag(DATASET, GAUSSIAN, MatrixId(7), 0, SystemId("s0"))
    return tuple(
        StoredMethod(
            name=PreconditionerName(name),
            config_digest="sha256:" + "d" * 64,
            config=parse_preconditioner_config({"type": "identity"}),
            presentation=ExecutedMethod(cohort.method(PreconditionerName(name)), ()),
            fit=NO_FIT,
            systems=(SystemProvenance(tag, UNSCALED_CONTEXT),),
            setup_events=pl.DataFrame(schema=SETUP_EVENT_SCHEMA),
            solve_attempts=pl.DataFrame(schema=SOLVE_ATTEMPT_SCHEMA),
            convergence=pl.DataFrame(schema=CONVERGENCE_SCHEMA),
            source=ResultSource(_result_path(name), _result_digest(name), REVISION),
            generation=NotApplicable(),
        )
        for name in METHOD_NAMES
    )


FAILED_METHOD = PreconditionerName("broken")
MISSING_METHOD = PreconditionerName("absent")
FAILED_DIGEST = "sha256:" + "f" * 64
UNTIMED_METHOD = PreconditionerName(METHOD_NAMES[0])
UNTIMED_GENERATION = Unavailable("no generation timing")
"""The generation of ``UNTIMED_METHOD``: listed as unavailable, never as zero seconds."""
TOTALS = WorkloadTotals(1, 1, 1, 0.5, 0.5, 0.25, 0.75, 0.75, UnknownPeakMemory())
"""The summary totals of every completed method; the report never reads them."""


@pytest.fixture
def results(
    stored_methods: tuple[StoredMethod, ...],
    prepared_cohort: Callable[..., PreparedComparisonPresentation],
) -> tuple[ReadOutcome, ...]:
    """Every stored method completed, plus one method that failed and one never run."""
    completed = tuple(
        ReadCompleted(
            CompletedResult(
                method,
                TOTALS,
                {},
                RuntimeEnvironment(SESSION_MACHINE, Unreported.UNKNOWN),
                MEASURED_AT,
            ),
            method.source.path,
            method.source.digest,
            UNTIMED_GENERATION if method.name == UNTIMED_METHOD else NotApplicable(),
        )
        for method in stored_methods
    )
    failure = MethodFailed(
        ComparisonMatrixFailureContext(
            ComparisonMatrixPhase.REALIZED_FACT_CAPTURE, FAILED_METHOD, DATASET, MatrixId(0)
        ),
        "RuntimeError",
        "no facts",
    )
    return (
        *completed,
        ReadFailed(
            failure,
            _result_path(FAILED_METHOD),
            FAILED_DIGEST,
            prepared_cohort(FAILED_METHOD).method(FAILED_METHOD),
        ),
        ResultMissing(MISSING_METHOD, _result_path(MISSING_METHOD)),
    )


@pytest.fixture
def presentation(
    prepared_cohort: Callable[..., PreparedComparisonPresentation],
    dataset_presentation: DatasetPresentation,
) -> GroupPresentation:
    cohort = prepared_cohort(*METHOD_NAMES)
    families = {
        "amg": PreconditionerType.AMG,
        "jacobi": PreconditionerType.JACOBI,
        "never": PreconditionerType.IDENTITY,
    }
    return GroupPresentation(
        scope=RecipeScope(dataset_presentation, GAUSSIAN),
        plot_styles={
            name: PreconditionerPlotStyle(cohort.method(PreconditionerName(name)), family)
            for name, family in families.items()
        },
        methods={
            PreconditionerName(name): GroupMethodPresentation(
                cohort.method(PreconditionerName(name)), ()
            )
            for name in families
        },
    )


@pytest.fixture
def sink_for(
    tmp_path: Path,
    notation: NotationPolicy,
    stored_methods: tuple[StoredMethod, ...],
    results: tuple[ReadOutcome, ...],
    split_records: tuple[DatasetSplitRecord, ...],
    dataset_presentation: DatasetPresentation,
) -> Callable[..., FileReportSink]:
    """Build a sink over the stored methods, writing into ``tmp_path / "report"``."""

    def build(
        methods: tuple[StoredMethod, ...] = stored_methods,
        figure_style: FigureStyleConfig = DEFAULT_STYLE,
    ) -> FileReportSink:
        return FileReportSink(
            tmp_path / "report",
            notation,
            SESSION_MACHINE,
            methods,
            results,
            split_records,
            {DATASET: dataset_presentation},
            figure_style,
        )

    return build


@pytest.fixture
def sink(sink_for: Callable[..., FileReportSink]) -> FileReportSink:
    return sink_for()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "report"


@pytest.fixture(autouse=True)
def _no_group_figure_drawing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drawing is covered by the figure tests; here only what the sink writes about a figure matters."""

    def stubbed_recipe(kind: FigureKind):
        def draw(data: FigureData, target: FigureTarget) -> FigureTarget:
            return _touch(target)

        return replace(group_recipe(kind), draw=draw)

    monkeypatch.setattr(group_plots, "group_recipe", stubbed_recipe)


def _scope_path(root: Path, scope: ReportScope) -> Path:
    return root.joinpath(*scope_directory(scope).parts)


def _metrics(directory: Path) -> dict[str, float]:
    return tomllib.loads((directory / METRICS_FILE).read_text(encoding="utf-8"))


def _names(directory: Path, suffix: str) -> set[str]:
    return {path.name for path in directory.iterdir() if path.suffix == suffix}


def _cards(directory: Path) -> dict[str, dict[str, Any]]:
    """Each written card's TOML payload, by file name."""
    return {
        name: tomllib.loads((directory / name).read_text(encoding="utf-8"))
        for name in _names(directory, ".toml")
        if name != METRICS_FILE
    }


def _key(metric: str, name: str) -> str:
    return method_metric_key(metric, name)


def _report_variant(
    group: RecipeProfileReport,
    report_type: type[RecipeProfileReport | WorkloadMixtureReport],
) -> RecipeProfileReport | WorkloadMixtureReport:
    membership = (GAUSSIAN,) if report_type is RecipeProfileReport else (GAUSSIAN, SINE)
    common = {
        "group_id": group.group_id,
        "label": (
            group.label
            if report_type is RecipeProfileReport
            else MatrixSetLabel(DATASET, membership)
        ),
        "n_matrices": group.n_matrices,
        "n_planned_rhs": group.n_planned_rhs,
        "observations": group.observations,
        "convergence": group.convergence,
        "summaries": group.summaries,
        "reference_selection": group.reference_selection,
        "recipe_membership": membership,
    }
    if report_type is RecipeProfileReport:
        return RecipeProfileReport(**common)
    return WorkloadMixtureReport(**common)


_GROUP_FILE_STEM = "Comparison_matrix_set_Test_problem_CG_Errors_k_20_N_100_-_Gaussian"

_COHORT_STEMS = (
    "convergence_factor",
    "iteration_means",
    "time_means_solve_own",
    "time_means_solve_common",
    "time_means_online_amortized_own",
    "time_means_online_amortized_common",
    "time_means_online_own",
    "time_means_online_common",
    "setup_means",
    "time_per_iteration",
    "iteration_distribution",
    "time_distribution_solve",
    "time_distribution_online",
    "time_distribution_online_amortized",
)
"""The figures drawn once per cohort: means, time per iteration, distributions and factors."""

_POOLED_STEMS = (
    "ecdf_iterations",
    "ecdf_solve",
    "ecdf_online",
    "ecdf_online_amortized",
    "performance_profile_solve",
    "performance_profile_online",
    "performance_profile_online_amortized",
    "paired_online_scatter",
    "paired_online_amortized_scatter",
    "speed_ratio_online_cdf",
    "speed_ratio_online_amortized_cdf",
)
"""The profile, paired and speed-ratio figures, pooled over every system of a mixture."""


def test_mixture_sink_draws_only_the_pooled_scale_free_figures(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(_report_variant(group, WorkloadMixtureReport), presentation=presentation)

    directory = _scope_path(root, MatrixSet(DATASET)) / GROUP_REPORT_DIR
    assert _names(directory, ".png") == {
        f"{stem}_{_GROUP_FILE_STEM}__mixture.png" for stem in _POOLED_STEMS
    }
    # pooled counts and iteration statistics are written per class only
    assert not (_scope_path(root, MatrixSet(DATASET)) / METRICS_FILE).exists()


def test_method_figures_are_drawn_with_the_configured_title_switch(
    sink_for: Callable[..., FileReportSink],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flags: list[bool] = []
    monkeypatch.setattr(
        open_report,
        "draw_method_figure",
        lambda target, *_, show_titles: flags.append(show_titles) or _touch(target),
    )

    sink_for(figure_style=FigureStyleConfig(show_titles=True)).register_method_figures(datasets={})

    assert set(flags) == {True}


def test_method_figures_are_written_with_cards_citing_their_method_result(
    stored_methods: tuple[StoredMethod, ...],
    sink: FileReportSink,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(open_report, "draw_method_figure", lambda target, *_, **__: _touch(target))
    jacobi = next(method for method in stored_methods if str(method.name) == "jacobi")

    sink.register_method_figures(datasets={})

    directory = root / METHOD_FIGURE_DIR
    figures = _names(directory, ".png")
    assert _names(directory, ".toml") == {name.replace(".png", ".toml") for name in figures}
    card = _cards(directory)["residual_history_Method_Method_jacobi.toml"]
    assert (card["stem"], card["scope"]["kind"], card["counts"]["dataset_ids"]) == (
        "residual_history_Method_Method_jacobi",
        "method",
        [DATASET],
    )
    assert [(m["method_id"], m["config_digest"]) for m in card["methods"]] == [
        (jacobi.name, jacobi.config_digest)
    ]
    assert card["source"]["methods"] == {
        jacobi.name: {
            "path": jacobi.source.path.as_posix(),
            "digest": jacobi.source.digest,
            "artifact_paths": ["convergence.parquet", "solve_attempts.parquet"],
        }
    }


def test_sink_writes_explicit_counts_and_ratio_metrics(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(group, presentation=presentation)
    sink.finalize()

    metrics = _metrics(_scope_path(root, scope_of_label(group.label)))
    assert metrics[_key("n_planned_rhs", "amg")] == 4
    assert metrics[_key("n_attempted_rhs", "amg")] == 4
    assert metrics[_key("n_converged", "amg")] == 3
    assert metrics[_key("success_rate", "amg")] == pytest.approx(0.75)
    assert metrics[_key("iterations_converged_median", "amg")] == 6.0
    assert metrics[_key("iterations_n_defined", "amg")] == 3
    assert metrics[_key("iterations_n_planned", "amg")] == 4
    # amg over jacobi online time: 1.5/2.5 and 2.5/3.0 on matrix 7, 4.5/9.5 on matrix 8
    assert metrics[_key("n_both_solved", "jacobi")] == 3
    assert metrics[_key("n_ratio", "jacobi")] == 3
    assert metrics[_key("n_matrices", "jacobi")] == 2
    assert metrics[_key("speed_ratio_median", "jacobi")] == pytest.approx(0.6)
    # two matrices are fewer than MIN_INTERVAL_MATRICES, so no interval is written
    assert {_key("speed_ratio_ci_low", "jacobi"), _key("speed_ratio_ci_high", "jacobi")}.isdisjoint(
        metrics
    )
    assert metrics[_key("n_reference_only", "never")] == 3


def test_never_converged_method_writes_counts_and_no_iteration_statistics(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(group, presentation=presentation)
    sink.finalize()

    metrics = _metrics(_scope_path(root, scope_of_label(group.label)))
    assert metrics[_key("success_rate", "never")] == 0.0
    assert {key for key in metrics if key.endswith("/never") and "iterations" in key} == {
        _key("iterations_n_defined", "never"),
        _key("iterations_n_planned", "never"),
    }
    assert metrics[_key("iterations_n_defined", "never")] == 0


@pytest.mark.figure_placeholders
def test_sink_writes_only_failure_aware_group_artifacts(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Whether a drawer declines (the break-even without a reference among the methods) is
    # drawer behaviour, which the drawing stub would hide.
    monkeypatch.setattr(group_plots, "group_recipe", group_recipe)

    sink.report(group, presentation=presentation)

    expected = {
        f"{stem}_{_GROUP_FILE_STEM}.png"
        for stem in (
            "workload_solve_bars",
            "workload_online_bars",
            "workload_online_amortized_bars",
            "full_cost_breakdown",
            "paired_online_scatter",
            "paired_online_amortized_scatter",
            "speed_ratio_online_cdf",
            "speed_ratio_online_amortized_cdf",
            "performance_profile_solve",
            "performance_profile_online",
            "performance_profile_online_amortized",
            "ecdf_iterations",
            "ecdf_solve",
            "ecdf_online",
            "ecdf_online_amortized",
            "matrix_heatmap_iterations",
            "convergence_factor",
            *_COHORT_STEMS,
        )
    }
    directory = _scope_path(root, scope_of_label(group.label)) / GROUP_REPORT_DIR
    assert _names(directory, ".png") == expected
    assert {path.name for path in directory.iterdir()} == (
        expected
        | {name.replace(".png", ".toml") for name in expected}
        | {name.replace(".png", ".parquet") for name in expected}
    )


def test_sink_skips_the_reference_figures_without_a_configured_reference(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(
        replace(group, reference_selection=NoReferenceConfigured()), presentation=presentation
    )
    sink.finalize()

    scope = _scope_path(root, scope_of_label(group.label))
    assert not [
        name
        for name in _names(scope / GROUP_REPORT_DIR, ".png")
        if name.startswith(("speed_ratio", "paired", "breakeven_online_amortized"))
    ]
    assert not [key for key in _metrics(scope) if key.startswith("speed_ratio")]


def test_group_figures_carry_cards_with_methods_parameters_and_sources(
    group: GroupAggregated,
    presentation: GroupPresentation,
    stored_methods: tuple[StoredMethod, ...],
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(
        replace(group, reference_selection=NoReferenceConfigured()), presentation=presentation
    )

    directory = _scope_path(root, scope_of_label(group.label)) / GROUP_REPORT_DIR
    card = _cards(directory)[f"workload_solve_bars_{_GROUP_FILE_STEM}.toml"]

    assert card["level"] == ReportLevelName.MATRIX_SET_RHS_TYPE.value
    assert [method["method_id"] for method in card["methods"]] == list(METHOD_NAMES)
    assert {
        name: (source["path"], source["digest"])
        for name, source in card["source"]["methods"].items()
    } == {
        method.name: (method.source.path.as_posix(), method.source.digest)
        for method in stored_methods
    }
    assert (card["table"], card["table_kind"]) == (
        f"workload_solve_bars_{_GROUP_FILE_STEM}.parquet",
        TableKind.WORKLOAD.value,
    )


def test_the_convergence_factor_card_cites_the_stored_residual_histories(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(group, presentation=presentation)

    directory = _scope_path(root, scope_of_label(group.label)) / GROUP_REPORT_DIR
    card = _cards(directory)[f"convergence_factor_{_GROUP_FILE_STEM}.toml"]

    assert {tuple(source["artifact_paths"]) for source in card["source"]["methods"].values()} == {
        (
            "setup_events.parquet",
            "solve_attempts.parquet",
            "summary.toml",
            "convergence.parquet",
        )
    }


def test_group_naming_a_method_without_a_stored_result_is_rejected(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink_for: Callable[..., FileReportSink],
) -> None:
    with pytest.raises(UnknownStoredMethodError):
        sink_for(methods=()).report(group, presentation=presentation)


def test_sink_finalizes_one_index_listing_exactly_the_written_figures(
    group: GroupAggregated,
    presentation: GroupPresentation,
    sink: FileReportSink,
    root: Path,
) -> None:
    sink.report(group, presentation=presentation)
    sink.report(
        replace(_report_variant(group, RecipeProfileReport), group_id="other"),
        presentation=presentation,
    )
    sink.finalize()

    directory = _scope_path(root, scope_of_label(group.label)) / GROUP_REPORT_DIR
    index = tomllib.loads((root / FIGURE_INDEX_FILE).read_text(encoding="utf-8"))
    assert index["splits"] == SPLITS_FILE
    relative = PurePosixPath(*directory.relative_to(root).parts)
    assert {path for entry in index["figures"] for path in entry["paths"]} == {
        (relative / file).as_posix()
        for name in _names(directory, ".png")
        for file in figure_files(name.removesuffix(".png"))
    }
    assert all(
        set(entry) == {"paths", "card", "kind", "level", "scope"} for entry in index["figures"]
    )
    with pytest.raises(RuntimeError):
        sink.finalize()


@pytest.fixture
def system() -> System:
    return System(DATASET, GAUSSIAN, MatrixId(7), 0, SystemId("s0"))


@pytest.fixture
def system_figure(
    tmp_path: Path,
    figure_method: FigureMethod,
    dataset_presentation: DatasetPresentation,
    system: System,
) -> StagedFigure:
    metadata = MethodFigureMetadata(
        kind=FigureKind.RESIDUAL_HISTORY,
        metric_definition="relative residual by iteration",
        report_level=ReportLevelName.SYSTEM,
        scope=SystemScope(dataset_presentation, system.recipe, system.matrix_id, 0),
        dataset_ids=(DATASET,),
        recipes=(system.recipe,),
        n_matrices=1,
        n_planned_rhs=1,
        reference_selection=NoReferenceConfigured(),
        timing_policy=TimingPolicy.DIAGNOSTIC_EXCLUDED_FROM_ONLINE,
        methods=(figure_method,),
        sources=(
            FigureSource(
                figure_method.method_id,
                ResultSource(_result_path("jacobi"), _result_digest("jacobi"), REVISION),
                ("convergence.parquet",),
            ),
        ),
        recipe_counts=(1,),
        aggregation_rule=MethodAggregationRule.PER_METHOD_ON_SYSTEM,
        recipe_weights=(1.0,),
        solver_contexts=(UNSCALED_CONTEXT,),
    )
    plan = FigurePlan("residual_history", "Residual History", metadata)
    return StagedFigure(plan, _touch(FigureTarget(tmp_path / "drawn", plan.stem)))


@pytest.fixture(autouse=True)
def _drawn_directory(tmp_path: Path) -> None:
    (tmp_path / "drawn").mkdir()


def test_a_system_is_recorded_inside_its_rhs_type_directory(
    system: System,
    system_figure: StagedFigure,
    sink: FileReportSink,
    root: Path,
    dataset_presentation: DatasetPresentation,
) -> None:
    metric = _key("iterations", "amg")
    sibling = replace(system, system_id=SystemId("entry/b 1"))  # same matrix, RHS and recipe
    sink.report_system(system, {metric: 3.0}, [system_figure])
    sink.report_system(sibling, {metric: 4.0}, [system_figure])
    sink.finalize()

    rhs_dir = _scope_path(root, system.rhs_type)
    assert _metrics(rhs_dir) == {
        f"system/entry_b_1/{metric}": 4.0,
        f"system/s0/{metric}": 3.0,
    }
    for key in ("s0", "entry_b_1"):
        assert {path.name for path in (rhs_dir / SYSTEM_DIR / key).iterdir()} == {
            "residual_history.png",
            "residual_history.toml",
        }
    assert {path.name for path in rhs_dir.iterdir()} == {SYSTEM_DIR, METRICS_FILE}
    card = _cards(rhs_dir / SYSTEM_DIR / "s0")["residual_history.toml"]
    assert (card["scope"]["kind"], card["level"]) == ("system", ReportLevelName.SYSTEM.value)


def test_two_system_ids_with_one_sanitized_key_are_rejected(
    system: System,
    system_figure: StagedFigure,
    sink: FileReportSink,
    root: Path,
) -> None:
    metric = _key("iterations", "amg")
    sink.report_system(replace(system, system_id=SystemId("a b")), {metric: 3.0}, [system_figure])

    with pytest.raises(ScopeKeyCollisionError) as raised:
        sink.report_system(
            replace(system, system_id=SystemId("a_b")), {metric: 4.0}, [system_figure]
        )

    assert (raised.value.key, raised.value.first, raised.value.second) == ("a_b", "a b", "a_b")
    assert {path.name for path in (_scope_path(root, system.rhs_type) / SYSTEM_DIR).iterdir()} == {
        "a_b"
    }


def test_one_stem_may_repeat_across_directories_but_not_within_one(
    system: System,
    system_figure: StagedFigure,
    sink: FileReportSink,
) -> None:
    other = replace(system, matrix_id=MatrixId(8), system_id=SystemId("s1"))
    sink.report_system(system, {}, [system_figure])
    sink.report_system(other, {}, [system_figure])

    with pytest.raises(DuplicateFigureNameError):
        sink.report_system(other, {}, [system_figure])


def test_finalizing_with_a_figure_missing_its_card_raises(
    system: System,
    system_figure: StagedFigure,
    sink: FileReportSink,
) -> None:
    sink.report_system(system, {}, [system_figure])
    sink._open().recorder._cards.clear()  # a recorded card lost: the invariant must catch it

    with pytest.raises(IncompleteFigureRecordsError):
        sink.finalize()


def test_finalize_writes_the_methods_splits_and_index_files(
    system: System,
    system_figure: StagedFigure,
    sink: FileReportSink,
    root: Path,
    stored_methods: tuple[StoredMethod, ...],
    results: tuple[ReadOutcome, ...],
    split_records: tuple[DatasetSplitRecord, ...],
    dataset_presentation: DatasetPresentation,
    notation: NotationPolicy,
) -> None:
    sink.report_system(system, {}, [system_figure])
    sink.finalize()

    datasets = {DATASET: dataset_presentation}
    named = (*(method.name for method in stored_methods), FAILED_METHOD)
    assert read_run_names(root / RUN_NAMES_FILE, named) == RunNames(
        session=render_session_title(ComparisonScopePresentation(dataset_presentation), notation),
        methods={
            **{
                method.name: render_method_label(method.presentation.prepared.compact, notation)
                for method in stored_methods
            },
            FAILED_METHOD: f"Method {FAILED_METHOD}",
        },
        scopes={
            scope: scope_run_name(scope, notation, datasets)
            for scope in (MatrixSet(system.dataset), system.rhs_type)
        },
    )

    card_dir = scope_directory(system.rhs_type) / SYSTEM_DIR / "s0"
    failed_presentation = next(
        read.presentation.configured for read in results if isinstance(read, ReadFailed)
    )
    not_applicable = {"status": "not_applicable"}
    assert tomllib.loads((root / METHODS_FILE).read_text(encoding="utf-8")) == {
        "machine": encode_machine(SESSION_MACHINE),
        "methods": {
            str(method.name): {
                "path": method.source.path.as_posix(),
                "digest": method.source.digest,
                "outcome": "completed",
                "fit": not_applicable,
                "presentation": encode_method_presentation(method.presentation.prepared.configured),
                **(
                    {
                        "generation": {"status": "unavailable", "reason": "no generation timing"},
                        "offline": {
                            "status": "unavailable",
                            "reason": "generation: no generation timing",
                        },
                    }
                    if method.name == UNTIMED_METHOD
                    else {"generation": not_applicable, "offline": not_applicable}
                ),
            }
            for method in stored_methods
        }
        | {
            str(FAILED_METHOD): {
                "path": _result_path(FAILED_METHOD).as_posix(),
                "digest": FAILED_DIGEST,
                "outcome": "failed",
                "presentation": encode_method_presentation(failed_presentation),
            },
            str(MISSING_METHOD): {
                "path": _result_path(MISSING_METHOD).as_posix(),
                "outcome": "missing",
            },
        },
    }
    assert read_methods_file(root / METHODS_FILE) == MethodsFile(
        SESSION_MACHINE,
        (
            *(
                ListedCompleted(
                    method.name,
                    method.source.path,
                    method.source.digest,
                    generation=(
                        UNTIMED_GENERATION if method.name == UNTIMED_METHOD else NotApplicable()
                    ),
                    fit=NotApplicable(),
                    offline=(
                        Unavailable("generation: no generation timing")
                        if method.name == UNTIMED_METHOD
                        else NotApplicable()
                    ),
                    presentation=method.presentation.prepared.configured,
                )
                for method in stored_methods
            ),
            ListedFailed(
                FAILED_METHOD, _result_path(FAILED_METHOD), FAILED_DIGEST, failed_presentation
            ),
            ListedMissing(MISSING_METHOD, _result_path(MISSING_METHOD)),
        ),
    )
    assert (root / SPLITS_FILE).read_bytes() == encode_split_records(split_records)
    card = _cards(root.joinpath(*card_dir.parts))["residual_history.toml"]
    assert tomllib.loads((root / FIGURE_INDEX_FILE).read_text(encoding="utf-8")) == {
        "splits": SPLITS_FILE,
        "figures": [
            {
                "paths": [
                    (card_dir / name).as_posix() for name in figure_files("residual_history")
                ],
                "card": (card_dir / card_name("residual_history")).as_posix(),
                "kind": system_figure.plan.metadata.kind.value,
                "level": ReportLevelName.SYSTEM.value,
                "scope": card["scope"]["display"],
            }
        ],
        "tables": [],
    }
