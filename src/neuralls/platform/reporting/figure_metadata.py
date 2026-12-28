"""Typed figure plans: the scientific context every figure is drawn and recorded with."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath

import polars as pl

from neuralls.domain.benchmarking.breakeven_full import BREAKEVEN_FULL_SCHEMA
from neuralls.domain.benchmarking.cost_curves import COST_CURVE_SCHEMA
from neuralls.domain.benchmarking.paired import PAIRED_SCHEMA, SPEED_RATIO_SCHEMA
from neuralls.domain.benchmarking.profiles import PROFILE_SERIES_SCHEMA
from neuralls.domain.benchmarking.scaling import MissingPoint, SeriesSlope
from neuralls.domain.benchmarking.selection import ReferenceSelection
from neuralls.domain.presentation.methods import ConfiguredMethodPresentation
from neuralls.domain.solver.models.figure_scope import FigureScope
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.reporting.cohorts import (
    COHORT_RATIO_OF_SUMS_SCHEMA,
    COHORT_SUMMARY_SCHEMA,
    Cohort,
)
from neuralls.domain.solver.reporting.matrix_breakdown import MATRIX_BREAKDOWN_SCHEMA
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.report_levels import ReportLevelName
from neuralls.domain.solver.reporting.summary import SUMMARY_SCHEMA, Population
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.figure_evidence import (
    FigureInterval,
    FigureTimingEvidence,
    MethodOutcomeCounts,
    SetupSharing,
)
from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.result_directory import ResultSource
from neuralls.platform.reporting.table_identity import GroupIdentity
from neuralls.shared.digest import Digest
from neuralls.shared.rhs_recipe import RhsRecipe
from neuralls.shared.scientific_description.policy import RenderProfile
from neuralls.shared.types import AnalysisId, DatasetId, PreconditionerName

CARD_PROFILE = RenderProfile(name="card", include_context=True)
"""Figure cards store the scope's full text on one line; wrapping is a drawing concern."""


class FigureKind(StrEnum):
    ONLINE_TIME = "online_time"
    SOLVE_TIME = "solve_time"
    PAIRED_TIME = "paired_time"
    PERFORMANCE_PROFILE = "performance_profile"
    ECDF_ITERATIONS = "ecdf_iterations"
    ECDF_TIME = "ecdf_time"
    SPEED_RATIO = "speed_ratio"
    BREAKEVEN = "breakeven"
    CONVERGENCE_FACTOR = "convergence_factor"
    ITERATION_MEANS = "iteration_means"
    TIME_MEANS = "time_means"
    SETUP_MEANS = "setup_means"
    TIME_PER_ITERATION = "time_per_iteration"
    ITERATION_DISTRIBUTION = "iteration_distribution"
    TIME_DISTRIBUTION = "time_distribution"
    MATRIX_HEATMAP = "matrix_heatmap"
    FULL_COST_BREAKDOWN = "full_cost_breakdown"
    BREAKEVEN_FULL = "breakeven_full"
    RESIDUAL_HISTORY = "residual_history"
    ENERGY_HISTORY = "energy_history"
    ITERATIONS_VS_N = "iterations_vs_n"
    TIME_VS_N = "time_vs_n"


HISTORY_FIGURE_KINDS: frozenset[FigureKind] = frozenset(
    {FigureKind.RESIDUAL_HISTORY, FigureKind.ENERGY_HISTORY}
)
"""Kinds drawn from one method's or one system's stored convergence histories."""

SCALING_FIGURE_KINDS: frozenset[FigureKind] = frozenset(
    {FigureKind.ITERATIONS_VS_N, FigureKind.TIME_VS_N}
)
"""Kinds drawn from a scaling analysis: each method followed across system sizes."""

GROUP_FIGURE_KINDS: frozenset[FigureKind] = (
    frozenset(FigureKind) - HISTORY_FIGURE_KINDS - SCALING_FIGURE_KINDS
)
"""Kinds drawn from a group outcome; each has a compact plotted table beside it."""

TABLE_SUFFIX = ".parquet"
"""A plotted table shares its figure's stem and directory; only the suffix differs."""


class TableKind(StrEnum):
    """The closed set of tables a group figure writes beside itself, each the frame it draws.

    ``PAIRED`` holds the per-system pairs of a scatter, ``SUMMARY`` one row of statistics per
    method, ``SERIES`` the points of a step curve, ``SPEED_RATIO`` one row of ratio statistics per
    compared method, ``WORKLOAD`` one row of workload sums per method and ``COST_CURVES``
    the cumulative cost of each side of a method/reference pair by RHS count.
    ``COHORT_SUMMARY`` and ``COHORT_RATIO_OF_SUMS`` hold per-method statistics behind a
    ``cohort`` column naming the one recipe of the class-level report they are drawn at
    (``domain/solver/reporting/cohorts.py``).
    ``MATRIX_BREAKDOWN`` holds one row per method and matrix, exactly the cells of a heatmap.
    ``FULL_COST_BREAKDOWN`` holds one row per method: its offline stages beside its online
    workload sums. ``BREAKEVEN_FULL`` holds one row per method with a known offline cost and
    method compared against: the pair count N* at which the two full costs are equal.
    """

    SUMMARY = "summary"
    SERIES = "series"
    PAIRED = "paired"
    SPEED_RATIO = "speed_ratio"
    WORKLOAD = "workload"
    COST_CURVES = "cost_curves"
    COHORT_SUMMARY = "cohort_summary"
    COHORT_RATIO_OF_SUMS = "cohort_ratio_of_sums"
    MATRIX_BREAKDOWN = "matrix_breakdown"
    FULL_COST_BREAKDOWN = "full_cost_breakdown"
    BREAKEVEN_FULL = "breakeven_full"


type TableSchema = Mapping[str, pl.DataType | type[pl.DataType]]

WORKLOAD_SCHEMA: TableSchema = {
    "method_id": pl.String,
    "n_planned_rhs": pl.Int64,
    "n_attempted_rhs": pl.Int64,
    "n_converged": pl.Int64,
    "workload_setup_s": pl.Float64,
    "workload_setup_amortized_s": pl.Float64,
    "workload_converged_solve_s": pl.Float64,
    "workload_failed_solve_s": pl.Float64,
    "workload_solve_s": pl.Float64,
    "workload_online_s": pl.Float64,
    "workload_online_amortized_s": pl.Float64,
}
"""One row per method: workload sums over its pairs, named by the vocabulary of
``domain/solver/README.md``.

``workload_converged_solve_s + workload_failed_solve_s`` is ``workload_solve_s``; adding
``workload_setup_s`` (every pair charged its matrix's setup) gives ``workload_online_s`` and adding
``workload_setup_amortized_s`` (the setup shared by the RHS of its matrix) gives
``workload_online_amortized_s``. Setup is one event per matrix serving all its RHS, so it is not
split by outcome.
"""

FULL_COST_BREAKDOWN_SCHEMA: TableSchema = {
    "method_id": pl.String,
    "generation_s": pl.Float64,
    "generation_status": pl.String,
    "dataset_generation_s": pl.Float64,
    "generation_share": pl.Float64,
    "generation_folds": pl.String,
    "fit_s": pl.Float64,
    "fit_status": pl.String,
    "fit_origin": pl.String,
    "workload_setup_s": pl.Float64,
    "workload_solve_s": pl.Float64,
    "full_s": pl.Float64,
    "full_status": pl.String,
}
"""One row per method: its offline stages and the pair workload sums of the report's workload.

A stage's seconds are null unless its status is ``known``, so a stage that does not apply and one
that is unavailable both carry no number and are told apart by the status. A known
``generation_s`` is ``generation_share`` of the dataset's whole ``dataset_generation_s``: the share
of its rows in the ``generation_folds`` the fit read of the pinned split, ``train`` for a POD fit
(fit inside the comparison) and ``train_and_validation`` for a neural training job. ``fit_origin``
is ``none``, ``inline`` (fit once inside the comparison before the timed setups, its measured time
is ``fit_s``) or ``job`` (fit ahead of time, its recorded time is ``fit_s``). ``full_s`` is the sum of the known offline seconds,
``workload_setup_s`` and ``workload_solve_s``, and is null when the status is
``offline_unavailable``: an unknown stage is never read as zero.
"""

TABLE_SCHEMAS: Mapping[TableKind, TableSchema] = {
    TableKind.SUMMARY: SUMMARY_SCHEMA,
    TableKind.SERIES: PROFILE_SERIES_SCHEMA,
    TableKind.PAIRED: PAIRED_SCHEMA,
    TableKind.SPEED_RATIO: SPEED_RATIO_SCHEMA,
    TableKind.WORKLOAD: WORKLOAD_SCHEMA,
    TableKind.COST_CURVES: COST_CURVE_SCHEMA,
    TableKind.COHORT_SUMMARY: COHORT_SUMMARY_SCHEMA,
    TableKind.COHORT_RATIO_OF_SUMS: COHORT_RATIO_OF_SUMS_SCHEMA,
    TableKind.MATRIX_BREAKDOWN: MATRIX_BREAKDOWN_SCHEMA,
    TableKind.FULL_COST_BREAKDOWN: FULL_COST_BREAKDOWN_SCHEMA,
    TableKind.BREAKEVEN_FULL: BREAKEVEN_FULL_SCHEMA,
}
"""The columns and dtypes, in order, of the table each kind stores; the frames come from the
domain statistics, so a schema change there reaches the stored tables through this mapping."""


@dataclass(frozen=True, slots=True)
class SiblingTable:
    """The figure has a table of the given kind with the same stem in the same directory."""

    name: str
    kind: TableKind


@dataclass(frozen=True, slots=True)
class SharedTable:
    """The figure draws from a table several figures of its directory share.

    The table is written once by the code that writes the directory, not with any one figure.
    """

    name: str


@dataclass(frozen=True, slots=True)
class NoTable:
    """The figure draws per-iteration histories, which stay in the compare artifacts."""


type FigureTable = SiblingTable | SharedTable | NoTable


class Statistic(StrEnum):
    """What a group figure draws of its metric.

    The values of the bar statistics are also the summary-table columns their bars are read from.
    ``QUANTILES`` draws a distribution whose box and whiskers are the summary's ``q05`` to ``q95``;
    ``MEAN_PER_MATRIX`` draws one mean per method and matrix; ``FULL_COST`` stacks a method's
    offline generation and fit, paid once per artifact, on its pair setup and solve sums over the
    report's workload; ``BREAKEVEN_FULL`` draws each method pair's offline break-even count.
    """

    WORKLOAD_SUM = "workload_sum"
    ECDF = "ecdf"
    PERFORMANCE_PROFILE = "performance_profile"
    PAIRED_VALUES = "paired_values"
    SPEED_RATIO_CDF = "speed_ratio_cdf"
    CUMULATIVE_COST = "cumulative_cost"
    MEAN_AND_MEDIAN = "mean_and_median"
    MEAN_OVER_SYSTEMS = "mean_over_systems"
    MEAN_OVER_MATRICES = "mean_over_matrices"
    RATIO_OF_SUMS = "ratio_of_sums"
    QUANTILES = "quantiles"
    MEAN_PER_MATRIX = "mean_per_matrix"
    FULL_COST = "full_cost"
    BREAKEVEN_FULL = "breakeven_full"


class FailureTreatment(StrEnum):
    CENSORED = "censored"
    OMITTED = "omitted"
    NONE = "none"


class ReferenceSelectionKind(StrEnum):
    CONFIGURED = "configured"
    NONE = "none"
    UNAVAILABLE = "unavailable"


class ReferenceUnavailableCauseKind(StrEnum):
    """The card's name for why a configured reference is unavailable."""

    FAILED = "failed"
    NOT_RUN = "not_run"


class TimingPolicy(StrEnum):
    """How a figure's timing numbers treat one-off setup against per-RHS solves."""

    SETUP_PER_MATRIX_PLUS_SOLVE_PER_RHS = (
        "setup once per dataset/matrix + solve-only time per attempted RHS"
    )
    DIAGNOSTIC_EXCLUDED_FROM_ONLINE = "diagnostic histories; excluded from online timing"


class GroupAggregationRule(StrEnum):
    """How a group figure combines the systems of its population into one number."""

    PER_PLANNED_SYSTEM = "one observation per planned (matrix, RHS) system"
    WORKLOAD_SUM = (
        "sum representative setup and solve-only event costs; recipe contributions follow planned RHS "
        "membership"
    )


class MethodAggregationRule(StrEnum):
    """Which convergence histories a method or system figure draws."""

    PER_ATTEMPTED_RHS = "one diagnostic history per attempted RHS"
    PER_METHOD_ON_SYSTEM = "one diagnostic history per method on this system"


@dataclass(frozen=True, slots=True)
class FigureMethod:
    """One method a figure draws: its identity, scientific presentation and config digest."""

    method_id: PreconditionerName
    presentation: ConfiguredMethodPresentation
    config_digest: Digest


@dataclass(frozen=True, slots=True)
class FigureSource:
    """The stored result files of one method that a figure was computed from.

    Attributes:
        method: The method whose result was read.
        result: Its result directory, the directory's digest and the revision that wrote it.
        artifact_paths: The files of the result directory the figure read.
    """

    method: PreconditionerName
    result: ResultSource
    artifact_paths: tuple[str, ...]


def method_source(
    method: PreconditionerName, result: ResultSource, *artifacts: Path
) -> FigureSource:
    """The source of a figure: ``artifacts`` of the result directory of ``method``."""
    return FigureSource(
        method=method,
        result=result,
        artifact_paths=tuple(artifact.as_posix() for artifact in artifacts),
    )


@dataclass(frozen=True, slots=True)
class _FigureContext:
    """What every figure records about the population, methods and sources it was drawn from."""

    kind: FigureKind
    metric_definition: str
    report_level: ReportLevelName
    scope: FigureScope
    dataset_ids: tuple[DatasetId, ...]
    recipes: tuple[RhsRecipe, ...]
    n_matrices: int
    n_planned_rhs: int
    reference_selection: ReferenceSelection
    timing_policy: TimingPolicy
    methods: tuple[FigureMethod, ...]
    sources: tuple[FigureSource, ...]
    recipe_counts: tuple[int, ...]
    recipe_weights: tuple[float, ...]
    solver_contexts: tuple[SolverTimingContext, ...]


@dataclass(frozen=True, slots=True)
class GroupFigureMetadata(_FigureContext):
    """Context of a figure aggregated over a group of systems.

    ``metric`` is the per-system quantity the figure summarizes, ``population`` the systems it
    is taken over and ``statistic`` what is drawn of it. ``failure_treatment`` says what the
    figure does with failed systems. The remaining fields record the evidence under the numbers:
    the ``interval`` drawn, the right-hand-side counts the metric divides setup over, how many
    systems each method has in each outcome, how reliable the times are, and how many systems a
    performance profile left out because the best value on them is 0 (``excluded_zero_best``, 0 for
    every other statistic). ``cohort`` says whether the figure draws one class or pools a
    mixture of ``recipes`` (``platform/reporting/cohort_variants.py``).
    """

    cohort: Cohort
    metric: MetricId
    population: Population
    statistic: Statistic
    failure_treatment: FailureTreatment
    aggregation_rule: GroupAggregationRule
    interval: FigureInterval
    setup_sharing: SetupSharing
    outcome_counts: tuple[MethodOutcomeCounts, ...]
    timing: FigureTimingEvidence
    excluded_zero_best: int

    def __post_init__(self) -> None:
        """Require a kind drawn from a group outcome."""
        if self.kind not in GROUP_FIGURE_KINDS:
            raise ValueError(f"{self.kind.value} is not a group figure kind")


@dataclass(frozen=True, slots=True)
class MethodFigureMetadata(_FigureContext):
    """Context of a convergence-history figure of one method or one system.

    Histories are diagnostics, so they summarize no metric and failed systems are drawn
    as they ended.
    """

    aggregation_rule: MethodAggregationRule

    def __post_init__(self) -> None:
        """Require a kind drawn from stored method histories."""
        if self.kind not in HISTORY_FIGURE_KINDS:
            raise ValueError(f"{self.kind.value} is not a method figure kind")


@dataclass(frozen=True, slots=True)
class NoSizeReference:
    """The figure draws no reference line against the size."""


@dataclass(frozen=True, slots=True)
class PowerLawReference:
    r"""The figure draws $C n^p$ for comparison, $p$ = ``exponent``, through its smallest value."""

    exponent: float


type SizeReference = NoSizeReference | PowerLawReference


@dataclass(frozen=True, slots=True)
class ScalingFigureSeries:
    """One method a scaling figure follows across sizes, on the figure's right-hand-side class.

    Attributes:
        series: Its index in the series table.
        presentation: The method as configured, as the first point that has it lists it.
        missing: The points that hold the figure's class and no row of the series.
    """

    series: int
    presentation: ConfiguredMethodPresentation
    missing: tuple[MissingPoint, ...]


@dataclass(frozen=True, slots=True)
class CitedFile:
    """A file a figure was computed from, by its name in its directory and its content digest."""

    name: str
    digest: Digest


@dataclass(frozen=True, slots=True)
class ScalingFigurePoint:
    """One size of a scaling figure, and the report it was read from.

    Attributes:
        experiment: The experiment of this size.
        matrix_set: The matrix set of its systems.
        n_dofs: The size of its systems.
        n_systems: The held-out systems of the figure's right-hand-side class its completed
            methods were run on; 0 where the experiment has none of that class.
        report: The experiment's report directory, relative to the checkout.
        files: The files of the report the analysis read.
    """

    experiment: CaseConfigKey
    matrix_set: DatasetId
    n_dofs: int
    n_systems: int
    report: PurePosixPath
    files: tuple[CitedFile, ...]


@dataclass(frozen=True, slots=True)
class ScalingFigureMetadata:
    """Context of a figure of a scaling analysis: one line per method across the points.

    The figure is of one class of right-hand sides, ``recipe``, on each point's one matrix
    set, the only scope a mean is drawn at. ``metrics`` are the per-system quantities drawn, one panel each, and ``statistic`` what
    is drawn of each at every point. ``slopes`` are the fitted exponents of every series for
    those metrics, the evidence a reader checks a line against.
    """

    kind: FigureKind
    metric_definition: str
    analysis: AnalysisId
    recipe: RhsRecipe
    metrics: tuple[MetricId, ...]
    statistic: Statistic
    reference: SizeReference
    series: tuple[ScalingFigureSeries, ...]
    slopes: tuple[SeriesSlope, ...]
    points: tuple[ScalingFigurePoint, ...]

    def __post_init__(self) -> None:
        """Require a kind drawn from a scaling analysis."""
        if self.kind not in SCALING_FIGURE_KINDS:
            raise ValueError(f"{self.kind.value} is not a scaling figure kind")

    @property
    def report_level(self) -> ReportLevelName:
        """A scaling figure spans several experiments, so it belongs to none of their levels."""
        return ReportLevelName.ANALYSIS


type FigureMetadata = GroupFigureMetadata | MethodFigureMetadata | ScalingFigureMetadata
"""The closed set of figure contexts; a card stores exactly one of them."""


@dataclass(frozen=True, slots=True)
class FigurePlan[M: FigureMetadata]:
    """All presentation and scientific context decided before drawing.

    ``title`` is fixed editorial wording; the subtitle is the metadata's scope rendered
    when the figure is drawn.
    """

    stem: str
    title: str
    metadata: M


def collision_key(name: str) -> str:
    """The case-folded safe spelling of file stem or name ``name``; equal keys collide."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).lower()


@dataclass(frozen=True, slots=True)
class StagedFigure:
    """A drawn figure, its files written at ``target``, together with the plan that describes it."""

    plan: FigurePlan
    target: FigureTarget

    def __post_init__(self) -> None:
        """Require the files to carry the planned stem."""
        if self.target.stem != self.plan.stem:
            raise ValueError(
                f"staged stem {self.target.stem!r} is not the planned stem {self.plan.stem!r}"
            )


@dataclass(frozen=True, slots=True)
class StagedTabledFigure:
    """A staged group figure with the table it plots and the identity of its group.

    The table is stored beside the figure with the identity columns appended.
    """

    figure: StagedFigure
    table: pl.DataFrame
    identity: GroupIdentity


type UploadableFigure = StagedFigure | StagedTabledFigure
"""A figure without a plotted table, or one with it; the card says which one is correct."""


MAX_SLUG_LENGTH = 80


def text_slug(text: str) -> str:
    """Turn rendered scientific text into a safe, human-readable file stem."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return stem[:MAX_SLUG_LENGTH].rstrip("_") or "figure"


@dataclass(slots=True)
class FigureSlugs:
    """Assigns each report subject one file stem derived from its rendered text.

    Subjects whose text collapses to the same stem get a numeric suffix in
    encounter order, so names stay unique and deterministic without exposing the
    machine id that keys the subject.
    """

    _by_subject: dict[str, str] = field(default_factory=dict)

    def slug(self, subject_key: str, rendered_text: str) -> str:
        """Return the stable stem of ``subject_key``, allocating it on first use."""
        existing = self._by_subject.get(subject_key)
        if existing is not None:
            return existing
        base = text_slug(rendered_text)
        taken = {value.lower() for value in self._by_subject.values()}
        candidate, index = base, 1
        while candidate.lower() in taken:
            index += 1
            suffix = f"_{index}"
            candidate = f"{base[: MAX_SLUG_LENGTH - len(suffix)].rstrip('_')}{suffix}"
        self._by_subject[subject_key] = candidate
        return candidate
