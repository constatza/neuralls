r"""Scaling of each method against the system size $n$, over several experiments.

A scaling analysis reads one experiment per size. A **point** is one experiment: its systems
view, and each of its methods' identity and offline cost. A **series** is one method on one
class of right-hand sides followed across the points, matched by `MethodIdentity` and never by
name, since the same method is fitted on another dataset, under another name, at every size.
Matching is strict: a series present at one point only has the slope `TooFewPoints`.

Every point must hold held-out systems of exactly one matrix set and one size: a system whose
matrix a fit read would flatter the fitted methods, a point of two sizes has no abscissa, and a
mean over several matrix sets or classes of right-hand sides would depend on how many systems
each happens to contribute, which is why a series never pools two classes.

The slope of a series is the ordinary least-squares fit of $\log y$ on $\log n$, so $y = C n^p$
gives $p$ exactly: 1 for work linear in $n$, 0 for an iteration count independent of it. It is
fitted only to a series whose every point has a value for all its planned systems: a mean over
the systems that converged is a mean over another subset at every size where some did not, and
a line through such means follows the subsets, not the method.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

import numpy as np
import polars as pl

from neuralls.domain.benchmarking.breakeven_full import BREAKEVEN_FULL_SCHEMA, breakeven_full
from neuralls.domain.presentation.methods import (
    MethodIdentity,
    MissingMethodPresentationError,
)
from neuralls.domain.solver.models.cost import StageCost
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.summary import SUMMARY_SCHEMA, Population, summarize
from neuralls.domain.solver.reporting.systems import HELD_OUT_COLUMN
from neuralls.shared.constants import DEFAULT_RANDOM_SEED
from neuralls.shared.rhs_recipe import RecipeKey
from neuralls.shared.types import DatasetId, PreconditionerName, SystemId

SCALING_METRICS = (MetricId.ITERATIONS, MetricId.SETUP_S, MetricId.SOLVE_S, MetricId.ONLINE_S)
"""What a series is drawn for: the iteration count and the three online times."""

MIN_SLOPE_POINTS = 2
"""A line needs two abscissae."""

SERIES_STATISTIC = "mean_over_systems"
"""The summary column a slope is fitted to: the mean over the point's held-out systems."""

LINEAR_EXPONENT: Final = 1.0
"""The slope of work proportional to the size, which a time is read against: a solver whose
time follows it is optimal in $n$."""

_POINT_COLUMNS: dict[str, pl.DataType | type[pl.DataType]] = {
    "series": pl.Int64,
    "recipe": pl.String,
    "point": pl.Int64,
    "n_dofs": pl.Int64,
}

SERIES_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {**_POINT_COLUMNS, **SUMMARY_SCHEMA}
"""One row per series, point and metric of `SCALING_METRICS`: the summary of the method's own
systems of the series' right-hand-side class at that point (``Population.OWN``), with the
series index, the class's recipe key, the point's position among the analysis's points and its
size. ``method`` is the method's name in that point's experiment. ``n_planned`` and
``n_defined`` say whether the point's statistic is over every planned system
(`incomplete_point`)."""

BREAKEVEN_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    **_POINT_COLUMNS,
    "reference_series": pl.Int64,
    **BREAKEVEN_FULL_SCHEMA,
}
"""The offline break-even table of every point and right-hand-side class, each row with its
point, its size and the series of both methods."""

_INCOMPLETE_POINT_FIELDS: dict[str, pl.DataType | type[pl.DataType]] = {
    "point": pl.Int64,
    "n_planned": pl.Int64,
    "n_defined": pl.Int64,
}


class SlopeStatus(StrEnum):
    """The stored state of a slope row: one per `Slope` variant."""

    FITTED = "fitted"
    TOO_FEW_POINTS = "too_few_points"
    NON_POSITIVE = "non_positive"
    INCOMPLETE_POINTS = "incomplete_points"


SLOPES_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "series": pl.Int64,
    "recipe": pl.String,
    "metric": pl.String,
    "slope_status": pl.String,
    "slope": pl.Float64,
    "n_sizes": pl.Int64,
    "incomplete_points": pl.List(pl.Struct(_INCOMPLETE_POINT_FIELDS)),
}
"""One row per series and metric. ``slope`` is set only for ``fitted``; ``n_sizes`` counts the
distinct sizes where the series has a value; ``incomplete_points`` lists, for
``incomplete_points`` only, the points whose statistic is not over every planned system."""


@dataclass(frozen=True, slots=True)
class NoCompletedMethod:
    """The point has no system: none of its experiment's methods completed."""


@dataclass(frozen=True, slots=True)
class NotHeldOut:
    """The point holds ``systems``, whose matrix a fit could have read."""

    systems: tuple[SystemId, ...]


@dataclass(frozen=True, slots=True)
class MixedMatrixSets:
    """The point's systems come from several matrix sets, ``matrix_sets`` sorted."""

    matrix_sets: tuple[DatasetId, ...]


@dataclass(frozen=True, slots=True)
class MixedSizes:
    """The point's systems do not have exactly one size.

    Attributes:
        sizes: The sizes they have, ascending; empty when no setup recorded one.
    """

    sizes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SharedIdentity:
    """``methods`` of the point are one method by their facts, so a series would hold both."""

    methods: tuple[PreconditionerName, ...]


type PointDefect = NoCompletedMethod | NotHeldOut | MixedMatrixSets | MixedSizes | SharedIdentity
"""Why an experiment is no point of a scaling analysis."""


@dataclass(frozen=True, slots=True, eq=False)
class SizePoint:
    """One experiment of a scaling analysis, as `size_point` accepted it.

    Attributes:
        systems: Its systems view (``SYSTEMS_SCHEMA``): held out, of one matrix set and size.
        methods: The identity of every method of ``systems``, no two alike.
        offline: Each method's whole offline cost, as its report lists it.
        matrix_set: The matrix set of its systems.
        n_dofs: The size of its systems.
    """

    systems: pl.DataFrame
    methods: Mapping[PreconditionerName, MethodIdentity]
    offline: Mapping[PreconditionerName, StageCost]
    matrix_set: DatasetId
    n_dofs: int


@dataclass(frozen=True, slots=True)
class SeriesKey:
    """What a series follows: one method on one class of right-hand sides."""

    identity: MethodIdentity
    recipe: RecipeKey


@dataclass(frozen=True, slots=True, eq=False)
class ScalingSeries:
    """Every method and right-hand-side class followed across the points.

    Attributes:
        keys: What each series follows; a series is named by its index here.
        sizes: The size of each point, in the analysis's order.
        frame: The series table (``SERIES_SCHEMA``).
    """

    keys: tuple[SeriesKey, ...]
    sizes: tuple[int, ...]
    frame: pl.DataFrame


@dataclass(frozen=True, slots=True)
class Fitted:
    """A fitted log-log slope."""

    slope: float


@dataclass(frozen=True, slots=True)
class TooFewPoints:
    """Fewer than two distinct sizes: no line."""


@dataclass(frozen=True, slots=True)
class NonPositive:
    """A value with no logarithm; ``value`` is the first such."""

    value: float


@dataclass(frozen=True, slots=True)
class IncompletePoint:
    """A point of a series whose statistic is over ``n_defined`` of its ``n_planned`` units."""

    point: int
    n_planned: int
    n_defined: int


@dataclass(frozen=True, slots=True)
class IncompletePoints:
    """No slope: at ``points`` the statistic leaves planned systems out.

    The systems it is over differ from size to size, so the values are no one series.
    """

    points: tuple[IncompletePoint, ...]


type LineFit = Fitted | TooFewPoints | NonPositive
"""What fitting a line to given values comes to."""

type Slope = LineFit | IncompletePoints


@dataclass(frozen=True, slots=True)
class SeriesSlope:
    """The slope of one series and metric against the size.

    Attributes:
        series: The series, by its index.
        recipe: The series' right-hand-side class.
        metric: The metric fitted.
        fit: The slope, or why the series has none.
        n_sizes: The distinct sizes where the series has a value.
    """

    series: int
    recipe: RecipeKey
    metric: MetricId
    fit: Slope
    n_sizes: int


def loglog_slope(sizes: Sequence[int], values: Sequence[float]) -> LineFit:
    r"""The least-squares slope of $\log$ ``values`` on $\log$ ``sizes``, paired in order."""
    for value in values:
        if not value > 0.0:
            return NonPositive(value)
    if len(set(sizes)) < MIN_SLOPE_POINTS:
        return TooFewPoints()
    slope, _ = np.polyfit(np.log(np.asarray(sizes, dtype=float)), np.log(values), 1)
    return Fitted(float(slope))


def size_point(
    systems: pl.DataFrame,
    methods: Mapping[PreconditionerName, MethodIdentity],
    offline: Mapping[PreconditionerName, StageCost],
) -> SizePoint | PointDefect:
    """One experiment as a point of a scaling analysis, or why it is none.

    Args:
        systems: The systems view (``SYSTEMS_SCHEMA``) of its completed methods.
        methods: The identity of every method of ``systems``.
        offline: Each method's whole offline cost.

    Raises:
        MissingMethodPresentationError: A method of ``systems`` has no identity.
    """
    if systems.is_empty():
        return NoCompletedMethod()
    fitted = systems.filter(~pl.col(HELD_OUT_COLUMN))
    if not fitted.is_empty():
        ids = fitted["system_id"].unique(maintain_order=True)
        return NotHeldOut(tuple(SystemId(system) for system in ids))
    matrix_sets = tuple(DatasetId(dataset) for dataset in sorted(systems["dataset"].unique()))
    if len(matrix_sets) != 1:
        return MixedMatrixSets(matrix_sets)
    sizes = tuple(sorted(systems["n_dofs"].drop_nulls().unique()))
    if len(sizes) != 1:
        return MixedSizes(sizes)
    taken: dict[MethodIdentity, PreconditionerName] = {}
    for name in sorted(systems["method"].unique()):
        method = PreconditionerName(name)
        identity = methods.get(method)
        if identity is None:
            raise MissingMethodPresentationError(method)
        other = taken.setdefault(identity, method)
        if other != method:
            return SharedIdentity((other, method))
    return SizePoint(systems, methods, offline, matrix_sets[0], sizes[0])


def scaling_series(
    points: Sequence[SizePoint], *, seed: int = DEFAULT_RANDOM_SEED
) -> ScalingSeries:
    """Each method's summary per right-hand-side class at every point, matched by identity.

    A class is summarized on its own systems only, never pooled with another. Series are
    numbered by first appearance: point order, then method name, then recipe key. A class a
    point's experiment does not hold has no row at that point.
    """
    series_of: dict[SeriesKey, int] = {}
    frames: list[pl.DataFrame] = []
    for index, point in enumerate(points):
        observations = point.systems.drop(HELD_OUT_COLUMN)
        classes = observations.select("method", "recipe").unique().sort("method", "recipe")
        for method, recipe in classes.rows():
            key = SeriesKey(point.methods[PreconditionerName(method)], RecipeKey(recipe))
            series_of.setdefault(key, len(series_of))
        for (recipe,), of_class in observations.sort("recipe").group_by(
            "recipe", maintain_order=True
        ):
            numbers = {
                method: series_of[
                    SeriesKey(point.methods[PreconditionerName(method)], RecipeKey(str(recipe)))
                ]
                for method in of_class["method"].unique()
            }
            summary = pl.concat(
                [
                    summarize(of_class, metric, Population.OWN, seed=seed)
                    for metric in SCALING_METRICS
                ]
            )
            frames.append(
                summary.with_columns(
                    series=pl.col("method").replace_strict(numbers, return_dtype=pl.Int64),
                    recipe=pl.lit(str(recipe), dtype=pl.String),
                    point=pl.lit(index, dtype=pl.Int64),
                    n_dofs=pl.lit(point.n_dofs, dtype=pl.Int64),
                ).select(list(SERIES_SCHEMA))
            )
    frame = pl.concat(frames) if frames else pl.DataFrame(schema=SERIES_SCHEMA)
    return ScalingSeries(
        tuple(series_of),
        tuple(point.n_dofs for point in points),
        frame.sort("series", "metric", "point"),
    )


def incomplete_point() -> pl.Expr:
    """Where a series row's statistic leaves planned units out: they have no value there.

    A system that did not converge has no iteration count or solve time, so the row's mean is
    over the others only; a setup time exists for every matrix whose setup completed, whatever
    became of its solves.
    """
    return pl.col("n_defined") < pl.col("n_planned")


def series_slopes(series: ScalingSeries) -> tuple[SeriesSlope, ...]:
    """The log-log slope of every series and metric against the size, in series-table order.

    A series with an `incomplete_point` has no slope. A point the series has no row at (its
    method did not complete there, or the experiment lacks its right-hand-side class) is
    simply absent, and the slope is fitted over the others.
    """
    slopes: list[SeriesSlope] = []
    for number, recipe, metric in (
        series.frame.select("series", "recipe", "metric").unique(maintain_order=True).rows()
    ):
        own = series.frame.filter((pl.col("series") == number) & (pl.col("metric") == metric))
        valued = own.filter(pl.col(SERIES_STATISTIC).is_not_null())
        incomplete = tuple(
            IncompletePoint(point, n_planned, n_defined)
            for point, n_planned, n_defined in own.filter(incomplete_point())
            .select(list(_INCOMPLETE_POINT_FIELDS))
            .rows()
        )
        fit: Slope = (
            IncompletePoints(incomplete)
            if incomplete
            else loglog_slope(valued["n_dofs"].to_list(), valued[SERIES_STATISTIC].to_list())
        )
        slopes.append(
            SeriesSlope(
                number, RecipeKey(recipe), MetricId(metric), fit, valued["n_dofs"].n_unique()
            )
        )
    return tuple(slopes)


def slopes_table(slopes: Sequence[SeriesSlope]) -> pl.DataFrame:
    """``slopes`` as a table with ``SLOPES_SCHEMA``."""
    return pl.DataFrame(
        [
            {
                "series": slope.series,
                "recipe": str(slope.recipe),
                "metric": slope.metric.value,
                "n_sizes": slope.n_sizes,
                "incomplete_points": [],
                **slope_fields(slope.fit),
            }
            for slope in slopes
        ],
        schema=SLOPES_SCHEMA,
    )


def slope_fields(fit: Slope) -> dict[str, object]:
    """The stored state of ``fit``: its status, and what only that state has."""
    match fit:
        case Fitted(slope=slope):
            return {"slope_status": SlopeStatus.FITTED.value, "slope": slope}
        case TooFewPoints():
            return {"slope_status": SlopeStatus.TOO_FEW_POINTS.value}
        case NonPositive():
            return {"slope_status": SlopeStatus.NON_POSITIVE.value}
        case IncompletePoints(points=points):
            return {
                "slope_status": SlopeStatus.INCOMPLETE_POINTS.value,
                "incomplete_points": [
                    {
                        "point": point.point,
                        "n_planned": point.n_planned,
                        "n_defined": point.n_defined,
                    }
                    for point in points
                ],
            }
        case unreachable:
            assert_never(unreachable)


def power_law(
    sizes: Sequence[int], exponent: float, *, through: tuple[int, float]
) -> tuple[float, ...]:
    r"""$C n^p$ at every size of ``sizes``, $p$ = ``exponent``, with $C$ set by the point ``through``."""
    anchor_size, anchor_value = through
    return tuple(anchor_value * (size / anchor_size) ** exponent for size in sizes)


def scaling_breakeven(
    points: Sequence[SizePoint], series: ScalingSeries, *, seed: int = DEFAULT_RANDOM_SEED
) -> pl.DataFrame:
    """The offline break-even of every method pair at every point, with ``BREAKEVEN_SCHEMA``.

    Each right-hand-side class of a point has its own rows, over its own systems only.
    ``series`` is `scaling_series` of the same ``points``, which names each row's two methods.
    """
    keys = ["point", "recipe", "method"]
    located = series.frame.select(*keys, "series", "n_dofs").unique()
    frames = [
        breakeven_full(of_class, point.offline, seed=seed)
        .with_columns(
            point=pl.lit(index, dtype=pl.Int64), recipe=pl.lit(str(recipe), dtype=pl.String)
        )
        .join(located, on=keys, how="left", maintain_order="left")
        .join(
            located.select(
                "point",
                "recipe",
                reference_method=pl.col("method"),
                reference_series=pl.col("series"),
            ),
            on=["point", "recipe", "reference_method"],
            how="left",
            maintain_order="left",
        )
        .select(list(BREAKEVEN_SCHEMA))
        for index, point in enumerate(points)
        for (recipe,), of_class in point.systems.drop(HELD_OUT_COLUMN)
        .sort("recipe")
        .group_by("recipe", maintain_order=True)
    ]
    return pl.concat(frames) if frames else pl.DataFrame(schema=BREAKEVEN_SCHEMA)
