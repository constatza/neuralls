"""The figures of a scaling analysis, drawn from its series table and recorded with their cards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import polars as pl

from neuralls.domain.benchmarking.scaling import SeriesSlope
from neuralls.platform.reporting.figure_card import card_name
from neuralls.platform.reporting.figure_formats import FigureTarget, figure_files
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
from neuralls.platform.reporting.figure_text import ConvergenceStatus, Legend, LegendEntry
from neuralls.platform.reporting.report_layout import ROOT_SCOPE_DIR
from neuralls.platform.reporting.scaling_panels import scaling_panels
from neuralls.platform.reporting.scaling_plots import draw_scaling_figure, series_key
from neuralls.platform.tracking.run_names import render_method_label
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import AnalysisId

SCALING_FIGURE_FILES: Final = tuple(
    name
    for recipe in scaling_recipes()
    for name in (*figure_files(recipe.stem), card_name(recipe.stem))
)
"""Every figure file and card a scaling analysis writes into its directory."""


@dataclass(frozen=True, slots=True, eq=False)
class ScalingFigureInputs:
    """What every figure of one scaling analysis is drawn and recorded from.

    Attributes:
        analysis: The analysis.
        series: Every method followed, in series order.
        points: Every size, in the analysis's order, with the report it was read from.
        slopes: The fitted exponent of every series and metric.
        frame: The series table (``SERIES_SCHEMA``), the one the directory stores.
    """

    analysis: AnalysisId
    series: tuple[ScalingFigureSeries, ...]
    points: tuple[ScalingFigurePoint, ...]
    slopes: tuple[SeriesSlope, ...]
    frame: pl.DataFrame


def scaling_metadata(
    recipe: ScalingFigureRecipe, inputs: ScalingFigureInputs
) -> ScalingFigureMetadata:
    """The card context of the figure of ``recipe``: the slopes of the metrics it draws only."""
    return ScalingFigureMetadata(
        kind=recipe.kind,
        metric_definition=recipe.metric_definition,
        analysis=inputs.analysis,
        metrics=recipe.metrics,
        statistic=recipe.statistic,
        reference=recipe.reference,
        series=inputs.series,
        slopes=tuple(slope for slope in inputs.slopes if slope.metric in recipe.metrics),
        points=inputs.points,
    )


def series_legend(series: tuple[ScalingFigureSeries, ...], notation: NotationPolicy) -> Legend:
    """Each series named by its method's label, keyed by `series_key`."""
    return Legend(
        {
            series_key(entry.series): LegendEntry(
                render_method_label(entry.presentation, notation), ConvergenceStatus.CONVERGED
            )
            for entry in series
        }
    )


def record_scaling_figures(recorder: FigureRecorder, inputs: ScalingFigureInputs) -> None:
    """Draw every scaling figure into the root of ``recorder`` and record it with its card."""
    legend = series_legend(inputs.series, recorder.notation)
    target_dir = recorder.directory(ROOT_SCOPE_DIR)
    with paper_style():
        for recipe in scaling_recipes():
            target = FigureTarget(target_dir, recipe.stem)
            draw_scaling_figure(
                target, scaling_panels(recipe, inputs.frame), legend, title=recipe.title
            )
            recorder.record(
                ROOT_SCOPE_DIR,
                StagedFigure(
                    FigurePlan(recipe.stem, recipe.title, scaling_metadata(recipe, inputs)), target
                ),
            )
