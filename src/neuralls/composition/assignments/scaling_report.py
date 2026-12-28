"""Scaling workflow: read the reports of several experiments back and follow each method across sizes.

Never solves, times or reads a result directory. Each point's ``methods.toml`` and
``systems.parquet`` are read, the points checked to have been timed on one machine, and the
series, slopes and break-evens, the figures drawn from the series with their cards, and last
the figure index written into ``reports/<case>/<config>/scaling/<id>``, which is emptied
first and removed again when the analysis fails, so it never holds a partial one.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from neuralls.composition.assignments.scaling_inputs import (
    PointReport,
    ScalingTarget,
    scaling_inputs,
)
from neuralls.composition.assignments.scaling_points import (
    PointRead,
    one_machine,
    read_point,
    sized_point,
)
from neuralls.domain.benchmarking.scaling import (
    RHS_CLASS_COLUMN,
    ScalingSeries,
    SeriesKey,
    SeriesSlope,
    SizePoint,
    scaling_breakeven,
    scaling_series,
    series_slopes,
    slopes_table,
)
from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    MethodIdentity,
    method_identity,
)
from neuralls.domain.presentation.render import IndistinguishableMethodsError
from neuralls.platform.config.analysis_units import narrow_to_analysis
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.case_file import CaseFile
from neuralls.platform.reporting.figure_metadata import (
    CitedFile,
    ScalingFigurePoint,
    ScalingFigureSeries,
)
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.figure_text import Legend, method_legend
from neuralls.platform.reporting.scaling_figures import (
    ScalingClassInputs,
    ScalingFigureInputs,
    record_scaling_figures,
)
from neuralls.platform.reporting.scaling_plots import series_key
from neuralls.platform.reporting.scaling_tables import (
    ScalingTables,
    series_fact_columns,
    write_scaling_tables,
)
from neuralls.shared.digest import content_digest
from neuralls.shared.rhs_recipe import RecipeKey, parse_recipe_key
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.scientific_description.models import FactIdentity
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import AnalysisId


class IndistinctSeriesError(ValueError):
    """Series of one figure that it would draw under one label.

    They are different methods by their facts, and the legend shows none of the facts that
    tell them apart.

    Attributes:
        analysis: The analysis.
        recipe: The right-hand-side class whose figures would draw them.
        differing: For each of those series, the facts of its method that not all of them share.
    """

    def __init__(
        self,
        analysis: AnalysisId,
        recipe: RecipeKey,
        differing: tuple[tuple[FactIdentity, ...], ...],
    ) -> None:
        self.analysis = analysis
        self.recipe = recipe
        self.differing = differing
        super().__init__(
            f"Analysis '{analysis}' follows methods its figures of '{recipe}' cannot tell apart: "
            f"they render to one label and differ only in {list(differing)}. Give the facts a "
            "symbol in the case's notation, or keep one of the methods."
        )


@dataclass(frozen=True, slots=True, eq=False)
class ScalingResult:
    """What a scaling analysis computes from its points.

    Attributes:
        machine: The machine every point was timed on.
        points: The points, in the analysis's order.
        series: Every method and right-hand-side class followed across the points.
        slopes: The fitted exponent of every series and metric.
        tables: The series, slopes and break-even tables.
    """

    machine: MachineEnvironment
    points: tuple[SizePoint, ...]
    series: ScalingSeries
    slopes: tuple[SeriesSlope, ...]
    tables: ScalingTables


def analyse_scaling(reads: Sequence[PointRead]) -> ScalingResult:
    """The series, slopes and break-evens of the points ``reads``, in their order.

    Raises:
        ExperimentMachineMismatchError: Two points were timed on different machines.
        Every error of `sized_point`.
    """
    machine = one_machine(reads)
    points = tuple(sized_point(read) for read in reads)
    series = scaling_series(points)
    slopes = series_slopes(series)
    return ScalingResult(
        machine,
        points,
        series,
        slopes,
        ScalingTables(
            series.frame, slopes_table(slopes, series), scaling_breakeven(points, series)
        ),
    )


def _presentations(
    reads: Sequence[PointRead],
) -> dict[MethodIdentity, ConfiguredMethodPresentation]:
    """Each method as the first of ``reads`` that has it lists it.

    A series is one method by its facts, so every point that has it presents it alike.
    """
    presentations: dict[MethodIdentity, ConfiguredMethodPresentation] = {}
    for read in reads:
        for listed in read.completed():
            presentations.setdefault(method_identity(listed.presentation), listed.presentation)
    return presentations


def _differing_facts(identities: Sequence[MethodIdentity]) -> tuple[tuple[FactIdentity, ...], ...]:
    """Per identity, its facts that not every one of ``identities`` has."""
    facts = [
        tuple(fact for part in identity.parts for fact in (*part.facts, *part.context_facts))
        for identity in identities
    ]
    shared = set(facts[0]).intersection(*facts[1:])
    return tuple(tuple(fact for fact in own if fact not in shared) for own in facts)


def class_legend(
    analysis: AnalysisId,
    recipe: RecipeKey,
    series: Sequence[tuple[ScalingFigureSeries, SeriesKey]],
    notation: NotationPolicy,
) -> Legend:
    """The label of each series of one right-hand-side class, keyed by `series_key`.

    The labels are rendered as a report renders its methods', so they are refused alike.

    Raises:
        IndistinctSeriesError: Two of the series render to one label.
    """
    keys = {series_key(entry.series): key for entry, key in series}
    try:
        return method_legend(
            {series_key(entry.series): entry.presentation for entry, _ in series}, notation
        )
    except IndistinguishableMethodsError as error:
        alike = [keys[name].identity for name in error.method_ids]
        raise IndistinctSeriesError(analysis, recipe, _differing_facts(alike)) from error


def figure_inputs(
    analysis: AnalysisId,
    reads: Sequence[PointRead],
    result: ScalingResult,
    cited: Sequence[tuple[CitedFile, ...]],
    notation: NotationPolicy,
) -> ScalingFigureInputs:
    """What the figures of ``analysis`` are drawn and recorded from, per right-hand-side class.

    Args:
        analysis: The analysis.
        reads: Its points as read back.
        result: `analyse_scaling` of ``reads``.
        cited: The files read of each point's report with their digests, in point order.
        notation: The notation the legends are rendered in.

    Raises:
        IndistinctSeriesError: Two series of one class render to one label.
    """
    presentations = _presentations(reads)
    numbered = tuple(enumerate(result.series.keys))
    classes: list[ScalingClassInputs] = []
    for recipe in dict.fromkeys(key.recipe for key in result.series.keys):
        series = tuple(
            (
                ScalingFigureSeries(
                    number, presentations[key.identity], result.series.missing[number]
                ),
                key,
            )
            for number, key in numbered
            if key.recipe == recipe
        )
        points = tuple(
            ScalingFigurePoint(
                read.report.experiment,
                point.matrix_set,
                point.n_dofs,
                point.systems.filter(pl.col("recipe") == recipe)["system_id"].n_unique(),
                read.report.report.path,
                files,
            )
            for read, point, files in zip(reads, result.points, cited, strict=True)
        )
        classes.append(
            ScalingClassInputs(
                parse_recipe_key(recipe),
                tuple(entry for entry, _ in series),
                class_legend(analysis, recipe, series, notation),
                points,
                tuple(slope for slope in result.slopes if slope.recipe == recipe),
                result.tables.series.filter(pl.col(RHS_CLASS_COLUMN) == recipe),
            )
        )
    return ScalingFigureInputs(analysis, tuple(classes))


def cite_files(report: PointReport) -> tuple[CitedFile, ...]:
    """The two files read of ``report``, each with the digest of its content now."""
    return tuple(CitedFile(file.name, content_digest(file)) for file in report.files)


def run_scaling_unit(unit: CaseFile, *, checkout: CheckoutRoot, target: ScalingTarget) -> Path:
    """Write the scaling analysis ``target`` from its points' reports; return its directory.

    Args:
        unit: The analysis unit (`narrow_to_analysis`).
        checkout: The checkout holding the points' reports and the analysis's directory.
        target: The analysis.

    Raises:
        UnknownAnalysisError: ``unit`` does not declare the analysis ``target`` names.
        IndistinctMethodFactsError: Two series of one class have the same facts.
        Every error of `read_point`, `analyse_scaling` and `figure_inputs`.
    """
    (analysis,) = narrow_to_analysis(unit, target.analysis).analyses
    inputs = scaling_inputs(analysis, checkout.path)
    reads = tuple(read_point(point) for point in inputs.points)
    result = analyse_scaling(reads)
    notation = unit.case.presentation.notation_policy()
    figures = figure_inputs(
        analysis.id, reads, result, tuple(cite_files(read.report) for read in reads), notation
    )
    directory = checkout.path.joinpath(*target.directory.path.parts)
    if directory.exists():
        shutil.rmtree(directory)
    try:
        directory.mkdir(parents=True)
        tables = write_scaling_tables(
            directory,
            result.tables,
            series_fact_columns(
                [
                    {entry.series: entry.presentation for entry in of_class.series}
                    for of_class in figures.classes
                ]
            ),
            [read.report.experiment for read in reads],
        )
        recorder = FigureRecorder(directory, notation, result.machine)
        record_scaling_figures(recorder, figures)
        recorder.write_analysis_index(tables)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory
