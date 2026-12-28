"""The figures of a scaling analysis, drawn from its series table and recorded with their cards."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from neuralls.domain.benchmarking.scaling import SeriesSlope
from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.figure_metadata import (
    FigurePlan,
    ScalingFigureMetadata,
    ScalingFigurePoint,
    ScalingFigureSeries,
    StagedFigure,
)
from neuralls.platform.reporting.figure_recipes import ScalingFigureRecipe, scaling_recipes
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.figure_style import paper_style
from neuralls.platform.reporting.figure_text import Legend
from neuralls.platform.reporting.report_layout import rhs_type_directory
from neuralls.platform.reporting.scaling_panels import scaling_panels
from neuralls.platform.reporting.scaling_plots import draw_scaling_figure
from neuralls.shared.rhs_recipe import RhsRecipe
from neuralls.shared.types import AnalysisId


@dataclass(frozen=True, slots=True, eq=False)
class ScalingClassInputs:
    """What the figures of one right-hand-side class are drawn and recorded from.

    Attributes:
        recipe: The class.
        series: Every method followed on it, in series order.
        legend: The label of each of ``series``, keyed by `series_key`, no two alike.
        points: Every size, in the analysis's order, with the report it was read from.
        slopes: The fitted exponent of every one of ``series`` and metric.
        frame: The rows of the series table (``SERIES_SCHEMA``) of ``series``.
    """

    recipe: RhsRecipe
    series: tuple[ScalingFigureSeries, ...]
    legend: Legend
    points: tuple[ScalingFigurePoint, ...]
    slopes: tuple[SeriesSlope, ...]
    frame: pl.DataFrame


@dataclass(frozen=True, slots=True, eq=False)
class ScalingFigureInputs:
    """What every figure of one scaling analysis is drawn and recorded from.

    Attributes:
        analysis: The analysis.
        classes: Its right-hand-side classes, each with its own figures.
    """

    analysis: AnalysisId
    classes: tuple[ScalingClassInputs, ...]


def scaling_metadata(
    recipe: ScalingFigureRecipe, analysis: AnalysisId, inputs: ScalingClassInputs
) -> ScalingFigureMetadata:
    """The card context of the figure of ``recipe``: the slopes of the metrics it draws only."""
    return ScalingFigureMetadata(
        kind=recipe.kind,
        metric_definition=recipe.metric_definition,
        analysis=analysis,
        recipe=inputs.recipe,
        metrics=recipe.metrics,
        statistic=recipe.statistic,
        reference=recipe.reference,
        series=inputs.series,
        slopes=tuple(slope for slope in inputs.slopes if slope.metric in recipe.metrics),
        points=inputs.points,
    )


def record_scaling_figures(recorder: FigureRecorder, inputs: ScalingFigureInputs) -> None:
    """Draw every scaling figure and record it with its card.

    The figures of a right-hand-side class go into its directory below the root of
    ``recorder``, as an experiment's report keeps the figures of one class apart.
    """
    with paper_style():
        for of_class in inputs.classes:
            scope_dir = rhs_type_directory(of_class.recipe)
            target_dir = recorder.directory(scope_dir)
            for recipe in scaling_recipes():
                target = FigureTarget(target_dir, recipe.stem)
                draw_scaling_figure(
                    target,
                    scaling_panels(recipe, of_class.frame),
                    of_class.legend,
                    title=recipe.title,
                )
                metadata = scaling_metadata(recipe, inputs.analysis, of_class)
                recorder.record(
                    scope_dir, StagedFigure(FigurePlan(recipe.stem, recipe.title, metadata), target)
                )
