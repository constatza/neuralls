"""What a scaling figure draws: one panel per metric, one line per method, the reference beside them.

Decided here from the series table of one right-hand-side class and the figure's recipe, with
no drawing, so the lines of a figure are a value that can be checked without one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

import polars as pl

from neuralls.domain.benchmarking.scaling import (
    MIN_SLOPE_POINTS,
    SERIES_STATISTIC,
    incomplete_point,
    power_law,
)
from neuralls.domain.solver.reporting.metrics import METRICS, MetricId
from neuralls.platform.reporting.figure_metadata import (
    NoSizeReference,
    PowerLawReference,
    SizeReference,
)
from neuralls.platform.reporting.figure_recipes import ScalingFigureRecipe

SIZE_AXIS_LABEL: Final = "System size $n$"

_INCOMPLETE_COLUMN: Final = "incomplete"


class MarkPopulation(StrEnum):
    """Which of a point's planned systems a drawn value is over."""

    COMPLETE = "complete"
    """All of them."""
    INCOMPLETE = "incomplete"
    """Only those the metric has a value for: the others failed."""


@dataclass(frozen=True, slots=True)
class LineMark:
    """One method's value at one size."""

    n_dofs: int
    value: float
    population: MarkPopulation


@dataclass(frozen=True, slots=True)
class ScalingLine:
    """One method's values at the sizes it has one, ascending in size.

    A method measured at one size only is a line of one mark, drawn as its marker alone.
    """

    series: int
    marks: tuple[LineMark, ...]

    @property
    def is_one_population(self) -> bool:
        """Whether every mark is over all its planned systems, so the marks are one series.

        Only then are they joined by a line: a line through means of another subset of
        systems at every size would read as a trend no method has.
        """
        return all(mark.population is MarkPopulation.COMPLETE for mark in self.marks)

    def marks_of(self, population: MarkPopulation) -> tuple[LineMark, ...]:
        """The marks over ``population``, ascending in size."""
        return tuple(mark for mark in self.marks if mark.population is population)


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
    """The panels of the figure of ``recipe`` over ``series``.

    Args:
        recipe: The figure's recipe.
        series: The rows of the series table (``SERIES_SCHEMA``) of one right-hand-side class.
    """
    return tuple(_panel(metric, recipe.reference, series) for metric in recipe.metrics)


def _panel(metric: MetricId, reference: SizeReference, series: pl.DataFrame) -> ScalingPanel:
    valued = (
        series.filter((pl.col("metric") == metric.value) & pl.col(SERIES_STATISTIC).is_not_null())
        .with_columns(incomplete_point().alias(_INCOMPLETE_COLUMN))
        .sort("series", "n_dofs")
    )
    lines = tuple(
        ScalingLine(
            number,
            tuple(
                LineMark(
                    n_dofs,
                    value,
                    MarkPopulation.INCOMPLETE if incomplete else MarkPopulation.COMPLETE,
                )
                for n_dofs, value, incomplete in own.select(
                    "n_dofs", SERIES_STATISTIC, _INCOMPLETE_COLUMN
                ).rows()
            ),
        )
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
            sizes = tuple(sorted({mark.n_dofs for line in lines for mark in line.marks}))
            if len(sizes) < MIN_SLOPE_POINTS:
                return NoReferenceLine()
            at_smallest = [
                mark.value
                for line in lines
                for mark in line.marks
                if mark.n_dofs == sizes[0] and mark.value > 0.0
            ]
            if not at_smallest:
                return NoReferenceLine()
            return ReferenceLine(
                exponent, sizes, power_law(sizes, exponent, through=(sizes[0], min(at_smallest)))
            )
        case unreachable:
            assert_never(unreachable)
