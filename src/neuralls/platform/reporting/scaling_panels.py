"""What a scaling figure draws: one panel per metric, one line per method, the reference beside them.

Decided here from the series table and the figure's recipe, with no drawing, so the lines of
a figure are a value that can be checked without one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, assert_never

import polars as pl

from neuralls.domain.benchmarking.scaling import MIN_SLOPE_POINTS, SERIES_STATISTIC, power_law
from neuralls.domain.solver.reporting.metrics import METRICS, MetricId
from neuralls.platform.reporting.figure_metadata import (
    NoSizeReference,
    PowerLawReference,
    SizeReference,
)
from neuralls.platform.reporting.figure_recipes import ScalingFigureRecipe

SIZE_AXIS_LABEL: Final = "System size $n$"


@dataclass(frozen=True, slots=True)
class ScalingLine:
    """One method's values at the sizes it has one, ascending in size.

    A method measured at one size only is a line of one point, drawn as its marker alone.
    """

    series: int
    sizes: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class NoReferenceLine:
    """The panel draws no reference: its recipe has none, or it has no line to anchor one to."""


@dataclass(frozen=True, slots=True)
class ReferenceLine:
    """A power law in the size, drawn through the smallest positive value at the smallest size."""

    exponent: float
    sizes: tuple[int, ...]
    values: tuple[float, ...]


type PanelReference = NoReferenceLine | ReferenceLine


@dataclass(frozen=True, slots=True)
class ScalingPanel:
    """One log-log panel: a metric's lines against the size."""

    metric: MetricId
    ylabel: str
    lines: tuple[ScalingLine, ...]
    reference: PanelReference


def scaling_panels(recipe: ScalingFigureRecipe, series: pl.DataFrame) -> tuple[ScalingPanel, ...]:
    """The panels of the figure of ``recipe`` over the series table ``series`` (``SERIES_SCHEMA``)."""
    return tuple(_panel(metric, recipe.reference, series) for metric in recipe.metrics)


def _panel(metric: MetricId, reference: SizeReference, series: pl.DataFrame) -> ScalingPanel:
    valued = series.filter(
        (pl.col("metric") == metric.value) & pl.col(SERIES_STATISTIC).is_not_null()
    ).sort("series", "n_dofs")
    lines = tuple(
        ScalingLine(number, tuple(own["n_dofs"]), tuple(own[SERIES_STATISTIC]))
        for (number,), own in valued.group_by("series", maintain_order=True)
    )
    return ScalingPanel(
        metric, f"Mean {METRICS[metric].label}", lines, _reference(reference, lines)
    )


def _reference(reference: SizeReference, lines: tuple[ScalingLine, ...]) -> PanelReference:
    match reference:
        case NoSizeReference():
            return NoReferenceLine()
        case PowerLawReference(exponent=exponent):
            sizes = tuple(sorted({size for line in lines for size in line.sizes}))
            if len(sizes) < MIN_SLOPE_POINTS:
                return NoReferenceLine()
            at_smallest = [
                value
                for line in lines
                for size, value in zip(line.sizes, line.values, strict=True)
                if size == sizes[0] and value > 0.0
            ]
            if not at_smallest:
                return NoReferenceLine()
            return ReferenceLine(
                exponent, sizes, power_law(sizes, exponent, through=(sizes[0], min(at_smallest)))
            )
        case unreachable:
            assert_never(unreachable)
