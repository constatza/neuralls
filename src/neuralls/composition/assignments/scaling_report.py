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
from typing import assert_never

import polars as pl

from neuralls.composition.assignments.scaling_inputs import (
    PointReport,
    ScalingTarget,
    scaling_inputs,
)
from neuralls.domain.benchmarking.scaling import (
    ScalingSeries,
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
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.units import narrow_to_analysis
from neuralls.platform.reporting.figure_metadata import (
    CitedFile,
    ScalingFigurePoint,
    ScalingFigureSeries,
)
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.methods_file import (
    ListedCompleted,
    ListedFailed,
    ListedMissing,
    MethodsFile,
    read_methods_file,
)
from neuralls.platform.reporting.scaling_figures import (
    ScalingFigureInputs,
    record_scaling_figures,
)
from neuralls.platform.reporting.scaling_tables import ScalingTables, write_scaling_tables
from neuralls.platform.reporting.stored_benchmark import MachineMismatchError
from neuralls.platform.reporting.systems_table import read_systems_table
from neuralls.shared.digest import content_digest
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.types import AnalysisId


@dataclass(frozen=True, slots=True, eq=False)
class PointRead:
    """One point's report as read back.

    Attributes:
        report: The report and the files read.
        methods: Its ``methods.toml``.
        systems: Its ``systems.parquet`` (``SYSTEMS_SCHEMA``).
    """

    report: PointReport
    methods: MethodsFile
    systems: pl.DataFrame

    def completed(self) -> tuple[ListedCompleted, ...]:
        """The methods the report lists as completed, in file order.

        A method that failed or has no result at this size has no times here, so its series
        simply lacks this size.
        """
        completed: list[ListedCompleted] = []
        for listed in self.methods.methods:
            match listed:
                case ListedCompleted():
                    completed.append(listed)
                case ListedFailed() | ListedMissing():
                    pass
                case unreachable:
                    assert_never(unreachable)
        return tuple(completed)


@dataclass(frozen=True, slots=True, eq=False)
class ScalingResult:
    """What a scaling analysis computes from its points.

    Attributes:
        machine: The machine every point was timed on.
        series: Every method followed across the points.
        slopes: The fitted exponent of every series and metric.
        n_systems: The held-out systems of each point's completed methods, in point order.
        tables: The series, slopes and break-even tables.
    """

    machine: MachineEnvironment
    series: ScalingSeries
    slopes: tuple[SeriesSlope, ...]
    n_systems: tuple[int, ...]
    tables: ScalingTables


def read_point(report: PointReport) -> PointRead:
    """Read the two files of ``report``.

    Raises:
        FileNotFoundError: The point's experiment has not been reported.
        BenchmarkSchemaMismatchError: Another neuralls version wrote its systems table.
        Every error of `read_methods_file`.
    """
    return PointRead(report, read_methods_file(report.methods), read_systems_table(report.systems))


def one_machine(reads: Sequence[PointRead]) -> MachineEnvironment:
    """The machine every point of ``reads`` was timed on.

    A series of times over points of two machines would show the machines, not the sizes.

    Raises:
        MachineMismatchError: A point was timed on another machine than the first.
    """
    first = reads[0]
    for read in reads[1:]:
        if read.methods.machine != first.methods.machine:
            raise MachineMismatchError(
                first.report.experiment,
                read.report.experiment,
                first.methods.machine,
                read.methods.machine,
            )
    return first.methods.machine


def size_point(read: PointRead) -> SizePoint:
    """``read`` as the point of a scaling analysis: its completed methods and their systems."""
    completed = read.completed()
    return SizePoint(
        systems=read.systems.filter(
            pl.col("method").is_in([str(listed.method) for listed in completed])
        ),
        methods={listed.method: method_identity(listed.presentation) for listed in completed},
        offline={listed.method: listed.offline for listed in completed},
    )


def analyse_scaling(reads: Sequence[PointRead]) -> ScalingResult:
    """The series, slopes and break-evens of the points ``reads``, in their order.

    Raises:
        MachineMismatchError: Two points were timed on different machines.
        NotHeldOutError: A point holds a system whose matrix a fit could have read.
        MixedSizesError: A point does not hold systems of exactly one size.
        AmbiguousSeriesError: Two methods of one point are one method by their facts.
    """
    machine = one_machine(reads)
    points = tuple(size_point(read) for read in reads)
    series = scaling_series(points)
    slopes = series_slopes(series)
    return ScalingResult(
        machine,
        series,
        slopes,
        tuple(point.systems["system_id"].n_unique() for point in points),
        ScalingTables(series.frame, slopes_table(slopes), scaling_breakeven(points, series)),
    )


def figure_series(
    reads: Sequence[PointRead], series: ScalingSeries
) -> tuple[ScalingFigureSeries, ...]:
    """Each series of ``series`` with its method as the first of ``reads`` that has it lists it.

    A series is one method by its facts, so every point that has it presents it alike.
    """
    presentations: dict[MethodIdentity, ConfiguredMethodPresentation] = {}
    for read in reads:
        for listed in read.completed():
            presentations.setdefault(method_identity(listed.presentation), listed.presentation)
    return tuple(
        ScalingFigureSeries(number, presentations[identity])
        for number, identity in enumerate(series.identities)
    )


def figure_inputs(
    analysis: AnalysisId,
    reads: Sequence[PointRead],
    result: ScalingResult,
    cited: Sequence[tuple[CitedFile, ...]],
) -> ScalingFigureInputs:
    """What the figures of ``analysis`` are drawn and recorded from.

    Args:
        analysis: The analysis.
        reads: Its points as read back.
        result: `analyse_scaling` of ``reads``.
        cited: The files read of each point's report with their digests, in point order.
    """
    points = tuple(
        ScalingFigurePoint(
            read.report.experiment, n_dofs, n_systems, read.report.report.path, files
        )
        for read, n_dofs, n_systems, files in zip(
            reads, result.series.sizes, result.n_systems, cited, strict=True
        )
    )
    return ScalingFigureInputs(
        analysis,
        figure_series(reads, result.series),
        points,
        result.slopes,
        result.tables.series,
    )


def cite_files(report: PointReport) -> tuple[CitedFile, ...]:
    """The two files read of ``report``, each with the digest of its content now."""
    return tuple(CitedFile(file.name, content_digest(file)) for file in report.files)


def run_scaling_unit(unit: CaseConfig, *, checkout: CheckoutRoot, target: ScalingTarget) -> Path:
    """Write the scaling analysis ``target`` from its points' reports; return its directory.

    Args:
        unit: The analysis unit (`narrow_to_analysis`).
        checkout: The checkout holding the points' reports and the analysis's directory.
        target: The analysis.

    Raises:
        UnknownAnalysisError: ``unit`` does not declare the analysis ``target`` names.
        Every error of `read_point` and `analyse_scaling`.
    """
    (analysis,) = narrow_to_analysis(unit, target.analysis).analyses
    inputs = scaling_inputs(analysis, checkout.path)
    reads = tuple(read_point(point) for point in inputs.points)
    result = analyse_scaling(reads)
    figures = figure_inputs(
        analysis.id, reads, result, tuple(cite_files(read.report) for read in reads)
    )
    directory = checkout.path.joinpath(*target.directory.path.parts)
    if directory.exists():
        shutil.rmtree(directory)
    try:
        directory.mkdir(parents=True)
        write_scaling_tables(directory, result.tables)
        recorder = FigureRecorder(directory, unit.presentation.notation_policy(), result.machine)
        record_scaling_figures(recorder, figures)
        recorder.write_analysis_index()
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory
