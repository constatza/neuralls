"""Scaling workflow: read the reports of several experiments back and follow each method across sizes.

Never solves, times or reads a result directory. Each point's ``methods.toml`` and
``systems.parquet`` are read, the points checked to have been timed on one machine, and the
series, slopes and break-evens written into ``reports/<case>/<config>/scaling/<id>``, which is
emptied first and removed again when the analysis fails, so it never holds a partial one.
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
    SizePoint,
    scaling_breakeven,
    scaling_series,
    scaling_slopes,
)
from neuralls.domain.presentation.methods import method_identity
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.units import narrow_to_analysis
from neuralls.platform.reporting.methods_file import (
    ListedCompleted,
    ListedFailed,
    ListedMissing,
    MethodsFile,
    read_methods_file,
)
from neuralls.platform.reporting.scaling_tables import ScalingTables, write_scaling_tables
from neuralls.platform.reporting.stored_benchmark import MachineMismatchError
from neuralls.platform.reporting.systems_table import read_systems_table
from neuralls.shared.runtime_environment import MachineEnvironment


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
        tables: The series, slopes and break-even tables.
    """

    machine: MachineEnvironment
    series: ScalingSeries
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
    return ScalingResult(
        machine,
        series,
        ScalingTables(series.frame, scaling_slopes(series), scaling_breakeven(points, series)),
    )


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
    result = analyse_scaling(tuple(read_point(point) for point in inputs.points))
    directory = checkout.path.joinpath(*target.directory.path.parts)
    if directory.exists():
        shutil.rmtree(directory)
    try:
        directory.mkdir(parents=True)
        write_scaling_tables(directory, result.tables)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory
