r"""Scaling of each method against the system size $n$, over several experiments.

A scaling analysis reads one experiment per size. A **point** is one experiment: its systems
view, and each of its methods' identity and offline cost. A **series** is one method followed
across the points, matched by `MethodIdentity` and never by name, since the same method is
fitted on another dataset, under another name, at every size. Matching is strict: a method
present at one point only is a one-point series, whose slope is `TooFewPoints`.

Every point must hold held-out systems of exactly one size: a system whose matrix a fit read
would flatter the fitted methods, and a point of two sizes has no abscissa.

The slope of a series is the ordinary least-squares fit of $\log y$ on $\log n$, so $y = C n^p$
gives $p$ exactly: 1 for work linear in $n$, 0 for an iteration count independent of it.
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
from neuralls.shared.types import PreconditionerName, SystemId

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
    "point": pl.Int64,
    "n_dofs": pl.Int64,
}

SERIES_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {**_POINT_COLUMNS, **SUMMARY_SCHEMA}
"""One row per series, point and metric of `SCALING_METRICS`: the summary of the method's own
systems at that point (``Population.OWN``), with the series index, the point's position among
the analysis's points and its size. ``method`` is the method's name in that point's experiment."""

BREAKEVEN_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    **_POINT_COLUMNS,
    "reference_series": pl.Int64,
    **BREAKEVEN_FULL_SCHEMA,
}
"""The offline break-even table of every point, each row with its point, its size and the series
of both methods."""


class SlopeStatus(StrEnum):
    """The stored state of a slope row: one per `Slope` variant."""

    FITTED = "fitted"
    TOO_FEW_POINTS = "too_few_points"
    NON_POSITIVE = "non_positive"


SLOPES_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "series": pl.Int64,
    "metric": pl.String,
    "slope_status": pl.String,
    "slope": pl.Float64,
    "n_points": pl.Int64,
}
"""One row per series and metric. ``slope`` is set only for ``fitted``; ``n_points`` counts the
points where the series has a value."""


class NotHeldOutError(ValueError):
    """A point holds systems whose matrix a fit could have read.

    Attributes:
        point: The point's position among the analysis's points.
        systems: Those systems.
    """

    def __init__(self, point: int, systems: tuple[SystemId, ...]) -> None:
        self.point = point
        self.systems = systems
        super().__init__(f"point {point} holds systems that are not held out: {systems}")


class MixedSizesError(ValueError):
    """A point whose systems do not have exactly one size.

    Attributes:
        point: The point's position among the analysis's points.
        sizes: The sizes its systems have, ascending; empty when no setup recorded one.
    """

    def __init__(self, point: int, sizes: tuple[int, ...]) -> None:
        self.point = point
        self.sizes = sizes
        super().__init__(f"point {point} must hold systems of one size, got {sizes}")


class AmbiguousSeriesError(ValueError):
    """Two methods of one point share an identity, so a series would hold both.

    Attributes:
        point: The point's position among the analysis's points.
        methods: The methods, by their names in that point's experiment.
    """

    def __init__(self, point: int, methods: tuple[PreconditionerName, ...]) -> None:
        self.point = point
        self.methods = methods
        super().__init__(f"methods {methods} of point {point} are one method by their facts")


@dataclass(frozen=True, slots=True, eq=False)
class SizePoint:
    """One experiment of a scaling analysis.

    Attributes:
        systems: Its systems view (``SYSTEMS_SCHEMA``).
        methods: The identity of every method of ``systems``.
        offline: Each method's whole offline cost, as its report lists it.
    """

    systems: pl.DataFrame
    methods: Mapping[PreconditionerName, MethodIdentity]
    offline: Mapping[PreconditionerName, StageCost]


@dataclass(frozen=True, slots=True, eq=False)
class ScalingSeries:
    """Every method followed across the points.

    Attributes:
        identities: The method of each series; a series is named by its index here.
        sizes: The size of each point, in the analysis's order.
        frame: The series table (``SERIES_SCHEMA``).
    """

    identities: tuple[MethodIdentity, ...]
    sizes: tuple[int, ...]
    frame: pl.DataFrame


@dataclass(frozen=True, slots=True)
class Fitted:
    """A fitted log-log slope over ``n_points`` sizes."""

    slope: float
    n_points: int


@dataclass(frozen=True, slots=True)
class TooFewPoints:
    """Fewer than two distinct sizes: no line."""

    n_points: int


@dataclass(frozen=True, slots=True)
class NonPositive:
    """A value with no logarithm; ``value`` is the first such."""

    value: float


type Slope = Fitted | TooFewPoints | NonPositive


@dataclass(frozen=True, slots=True)
class SeriesSlope:
    """The slope of one series and metric against the size.

    Attributes:
        series: The series, by its index.
        metric: The metric fitted.
        fit: The slope, or why the series has none.
        n_points: The points where the series has a value.
    """

    series: int
    metric: MetricId
    fit: Slope
    n_points: int


def loglog_slope(sizes: Sequence[int], values: Sequence[float]) -> Slope:
    r"""The least-squares slope of $\log$ ``values`` on $\log$ ``sizes``, paired in order."""
    for value in values:
        if not value > 0.0:
            return NonPositive(value)
    n_points = len(set(sizes))
    if n_points < MIN_SLOPE_POINTS:
        return TooFewPoints(n_points)
    slope, _ = np.polyfit(np.log(np.asarray(sizes, dtype=float)), np.log(values), 1)
    return Fitted(float(slope), n_points)


def point_size(index: int, point: SizePoint) -> int:
    """The one size of the held-out systems of ``point``, the ``index``-th of its analysis.

    Raises:
        NotHeldOutError: A system of the point is not held out.
        MixedSizesError: Its systems have several sizes, or none was recorded.
    """
    fitted = point.systems.filter(~pl.col(HELD_OUT_COLUMN))
    if not fitted.is_empty():
        ids = fitted["system_id"].unique(maintain_order=True)
        raise NotHeldOutError(index, tuple(SystemId(system) for system in ids))
    sizes = tuple(sorted(point.systems["n_dofs"].drop_nulls().unique()))
    if len(sizes) != 1:
        raise MixedSizesError(index, sizes)
    return sizes[0]


def scaling_series(
    points: Sequence[SizePoint], *, seed: int = DEFAULT_RANDOM_SEED
) -> ScalingSeries:
    """Each method's summary at every point, matched across points by identity.

    Series are numbered by first appearance: point order, then method name.

    Raises:
        NotHeldOutError: A point holds a system that is not held out.
        MixedSizesError: A point does not hold systems of exactly one size.
        AmbiguousSeriesError: Two methods of one point share an identity.
        MissingMethodPresentationError: A method of a point's systems has no identity.
    """
    series_of: dict[MethodIdentity, int] = {}
    sizes: list[int] = []
    frames: list[pl.DataFrame] = []
    for index, point in enumerate(points):
        n_dofs = point_size(index, point)
        sizes.append(n_dofs)
        names = _series_names(index, point, series_of)
        observations = point.systems.drop(HELD_OUT_COLUMN)
        summary = pl.concat(
            [
                summarize(observations, metric, Population.OWN, seed=seed)
                for metric in SCALING_METRICS
            ]
        )
        frames.append(
            summary.with_columns(
                series=pl.col("method").replace_strict(names, return_dtype=pl.Int64),
                point=pl.lit(index, dtype=pl.Int64),
                n_dofs=pl.lit(n_dofs, dtype=pl.Int64),
            ).select(list(SERIES_SCHEMA))
        )
    frame = pl.concat(frames) if frames else pl.DataFrame(schema=SERIES_SCHEMA)
    return ScalingSeries(tuple(series_of), tuple(sizes), frame.sort("series", "metric", "point"))


def _series_names(
    index: int, point: SizePoint, series_of: dict[MethodIdentity, int]
) -> dict[str, int]:
    """The series of each method of ``point``, numbering identities ``series_of`` lacks."""
    names: dict[str, int] = {}
    taken: dict[MethodIdentity, PreconditionerName] = {}
    for name in sorted(point.systems["method"].unique()):
        method = PreconditionerName(name)
        identity = point.methods.get(method)
        if identity is None:
            raise MissingMethodPresentationError(method)
        other = taken.setdefault(identity, method)
        if other != method:
            raise AmbiguousSeriesError(index, (other, method))
        names[name] = series_of.setdefault(identity, len(series_of))
    return names


def series_slopes(series: ScalingSeries) -> tuple[SeriesSlope, ...]:
    """The log-log slope of every series and metric against the size, in series-table order.

    A point where the series has no value (no system the metric is defined on) is left out,
    so a method that failed at one size is fitted over the others.
    """
    valued = series.frame.filter(pl.col(SERIES_STATISTIC).is_not_null())
    slopes: list[SeriesSlope] = []
    for number, metric in (
        series.frame.select("series", "metric").unique(maintain_order=True).rows()
    ):
        own = valued.filter((pl.col("series") == number) & (pl.col("metric") == metric))
        fit = loglog_slope(own["n_dofs"].to_list(), own[SERIES_STATISTIC].to_list())
        slopes.append(SeriesSlope(number, MetricId(metric), fit, own.height))
    return tuple(slopes)


def slopes_table(slopes: Sequence[SeriesSlope]) -> pl.DataFrame:
    """``slopes`` as a table with ``SLOPES_SCHEMA``."""
    return pl.DataFrame(
        [
            {
                "series": slope.series,
                "metric": slope.metric.value,
                "n_points": slope.n_points,
                **slope_fields(slope.fit),
            }
            for slope in slopes
        ],
        schema=SLOPES_SCHEMA,
    )


def slope_fields(fit: Slope) -> dict[str, object]:
    """The stored state of ``fit``: its status, and the slope of a fitted one."""
    match fit:
        case Fitted(slope=slope):
            return {"slope_status": SlopeStatus.FITTED.value, "slope": slope}
        case TooFewPoints():
            return {"slope_status": SlopeStatus.TOO_FEW_POINTS.value}
        case NonPositive():
            return {"slope_status": SlopeStatus.NON_POSITIVE.value}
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

    ``series`` is `scaling_series` of the same ``points``, which names each row's two methods.
    """
    located = series.frame.select("point", "method", "series", "n_dofs").unique()
    frames = [
        breakeven_full(point.systems.drop(HELD_OUT_COLUMN), point.offline, seed=seed)
        .with_columns(point=pl.lit(index, dtype=pl.Int64))
        .join(located, on=["point", "method"], how="left", maintain_order="left")
        .join(
            located.select(
                "point",
                reference_method=pl.col("method"),
                reference_series=pl.col("series"),
            ),
            on=["point", "reference_method"],
            how="left",
            maintain_order="left",
        )
        .select(list(BREAKEVEN_SCHEMA))
        for index, point in enumerate(points)
    ]
    return pl.concat(frames) if frames else pl.DataFrame(schema=BREAKEVEN_SCHEMA)
