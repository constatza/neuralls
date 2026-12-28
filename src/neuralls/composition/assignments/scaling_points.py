"""The points of a scaling analysis: each experiment's report read back and checked.

A point that cannot be one is refused by the experiment it is, since that is what a user
changes or runs again; the pure check itself (`domain.benchmarking.scaling.size_point`) knows
no experiment and returns the defect as data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

import polars as pl

from neuralls.composition.assignments.scaling_inputs import PointReport
from neuralls.domain.benchmarking.scaling import (
    MixedMatrixSets,
    MixedSizes,
    NoCompletedMethod,
    NotHeldOut,
    SharedIdentity,
    SizePoint,
    size_point,
)
from neuralls.domain.presentation.methods import method_identity
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.methods_file import (
    ListedCompleted,
    ListedFailed,
    ListedMissing,
    MethodsFile,
    read_methods_file,
)
from neuralls.platform.reporting.stored_benchmark import MachineMismatchError
from neuralls.platform.reporting.systems_table import read_systems_table
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.types import DatasetId, PreconditionerName, SystemId


class MissingPointReportError(FileNotFoundError):
    """A file the analysis reads of a point's report does not exist.

    Attributes:
        experiment: The point's experiment, whose report has not been written.
        file: The missing file.
    """

    def __init__(self, experiment: CaseConfigKey, file: Path) -> None:
        self.experiment = experiment
        self.file = file
        super().__init__(f"the report of '{experiment}' has no '{file.name}': {file}")


class ScalingPointError(ValueError):
    """An experiment that cannot be a point of a scaling analysis.

    Attributes:
        experiment: The experiment.
    """

    def __init__(self, experiment: CaseConfigKey, reason: str) -> None:
        self.experiment = experiment
        super().__init__(f"'{experiment}' cannot be a point of a scaling analysis: {reason}")


class EmptyPointError(ScalingPointError):
    """None of the experiment's methods completed, so it has no system to follow."""

    def __init__(self, experiment: CaseConfigKey) -> None:
        super().__init__(experiment, "none of its methods completed")


class NotHeldOutError(ScalingPointError):
    """The experiment ran systems whose matrix a fit could have read.

    Attributes:
        systems: Those systems.
    """

    def __init__(self, experiment: CaseConfigKey, systems: tuple[SystemId, ...]) -> None:
        self.systems = systems
        super().__init__(experiment, f"its systems {systems} are not held out")


class MixedMatrixSetsError(ScalingPointError):
    """The experiment ran systems of several matrix sets, whose mean no size stands for.

    Attributes:
        matrix_sets: The matrix sets, sorted.
    """

    def __init__(self, experiment: CaseConfigKey, matrix_sets: tuple[DatasetId, ...]) -> None:
        self.matrix_sets = matrix_sets
        super().__init__(experiment, f"it must hold one matrix set, and holds {list(matrix_sets)}")


class MixedSizesError(ScalingPointError):
    """The experiment's systems do not have exactly one size.

    Attributes:
        sizes: The sizes they have, ascending; empty when no setup recorded one.
    """

    def __init__(self, experiment: CaseConfigKey, sizes: tuple[int, ...]) -> None:
        self.sizes = sizes
        super().__init__(experiment, f"its systems must have one size, and have {list(sizes)}")


class AmbiguousSeriesError(ScalingPointError):
    """Two methods of the experiment are one method by their facts, so a series would hold both.

    Attributes:
        methods: The methods, by their names in the experiment.
    """

    def __init__(self, experiment: CaseConfigKey, methods: tuple[PreconditionerName, ...]) -> None:
        self.methods = methods
        super().__init__(
            experiment, f"its methods {[str(method) for method in methods]} have the same facts"
        )


class ExperimentMachineMismatchError(MachineMismatchError):
    """Two experiments whose reports one analysis reads were timed on different machines.

    Attributes:
        first: The experiment whose machine the others are checked against.
        other: The experiment timed elsewhere.
    """

    def __init__(
        self,
        first: CaseConfigKey,
        other: CaseConfigKey,
        first_machine: MachineEnvironment,
        other_machine: MachineEnvironment,
    ) -> None:
        self.first = first
        self.other = other
        super().__init__(f"the experiments '{first}' and '{other}'", first_machine, other_machine)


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

    def failed(self) -> tuple[ListedFailed, ...]:
        """The methods the report lists as failed, in file order."""
        failed: list[ListedFailed] = []
        for listed in self.methods.methods:
            match listed:
                case ListedFailed():
                    failed.append(listed)
                case ListedCompleted() | ListedMissing():
                    pass
                case unreachable:
                    assert_never(unreachable)
        return tuple(failed)


def read_point(report: PointReport) -> PointRead:
    """Read the two files of ``report``.

    Raises:
        MissingPointReportError: The point's experiment has not been reported.
        BenchmarkSchemaMismatchError: Another neuralls version wrote its systems table.
        Every error of `read_methods_file`.
    """
    for file in report.files:
        if not file.is_file():
            raise MissingPointReportError(report.experiment, file)
    return PointRead(report, read_methods_file(report.methods), read_systems_table(report.systems))


def sized_point(read: PointRead) -> SizePoint:
    """``read`` as the point of a scaling analysis: its completed methods and their systems.

    Raises:
        EmptyPointError: None of its methods completed.
        NotHeldOutError: It holds a system whose matrix a fit could have read.
        MixedMatrixSetsError: Its systems come from several matrix sets.
        MixedSizesError: Its systems do not have exactly one size.
        AmbiguousSeriesError: Two of its methods are one method by their facts.
    """
    completed = read.completed()
    experiment = read.report.experiment
    point = size_point(
        systems=read.systems.filter(
            pl.col("method").is_in([str(listed.method) for listed in completed])
        ),
        methods={listed.method: method_identity(listed.presentation) for listed in completed},
        offline={listed.method: listed.offline for listed in completed},
        failed=[method_identity(listed.presentation) for listed in read.failed()],
    )
    match point:
        case SizePoint():
            return point
        case NoCompletedMethod():
            raise EmptyPointError(experiment)
        case NotHeldOut(systems=systems):
            raise NotHeldOutError(experiment, systems)
        case MixedMatrixSets(matrix_sets=matrix_sets):
            raise MixedMatrixSetsError(experiment, matrix_sets)
        case MixedSizes(sizes=sizes):
            raise MixedSizesError(experiment, sizes)
        case SharedIdentity(methods=methods):
            raise AmbiguousSeriesError(experiment, methods)
        case unreachable:
            assert_never(unreachable)


def one_machine(reads: Sequence[PointRead]) -> MachineEnvironment:
    """The machine every point of ``reads`` was timed on.

    A series of times over points of two machines would show the machines, not the sizes.

    Raises:
        ExperimentMachineMismatchError: A point was timed on another machine than the first.
    """
    first = reads[0]
    for read in reads[1:]:
        if read.methods.machine != first.methods.machine:
            raise ExperimentMachineMismatchError(
                first.report.experiment,
                read.report.experiment,
                first.methods.machine,
                read.methods.machine,
            )
    return first.methods.machine
