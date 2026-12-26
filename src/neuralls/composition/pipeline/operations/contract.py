"""What an operation is to the pipeline: the stages it plans and the work each of them runs.

An operation module is an adapter. It plans its stages from the loaded configs, and names the
work function (`composition/work`) that ``neuralls stage`` calls with the unit file. The code dep
of its stages is the import closure of that function's module, so an edit to an adapter, or to
anything only the render uses, never reruns a stage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from neuralls.composition.pipeline.code_closure import ModuleName
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.domain.pipeline.operation import OperationName
from neuralls.domain.pipeline.paths import RepoPath, RootedPath
from neuralls.domain.pipeline.stage import Out, StageName
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import TomlValue


class MachineUse(Enum):
    """Whether a stage's outs depend on the machine that runs it."""

    TIMED = auto()
    """It records times: another machine, or another thread count, reruns it."""
    FREE = auto()
    """It times nothing its outs are compared by."""


@dataclass(frozen=True, slots=True)
class PlannedOut:
    """An out of a planned stage.

    Attributes:
        out: The out.
        longest_file: For a directory, the longest path its operation always writes inside it;
            empty for a file. The render checks both against Windows' path limit.
    """

    out: Out
    longest_file: str = ""


@dataclass(frozen=True, slots=True)
class StagePlan:
    """One stage as its operation plans it, before the parts every stage shares.

    Attributes:
        name: The stage's name, unique in its ``dvc.yaml``.
        unit: Its unit file.
        document: The unit file's TOML mapping, header included.
        inputs: What it reads besides its unit, its code and the runtime versions.
        outs: What it writes.
        machine: Whether it is timed.
    """

    name: StageName
    unit: RepoPath
    document: Mapping[str, TomlValue]
    inputs: tuple[RepoPath | RootedPath, ...]
    outs: tuple[PlannedOut, ...]
    machine: MachineUse


type StageWork = Callable[[Path, NeurallsSettings], tuple[Path, ...]]
"""Runs the unit file at a path with the machine's roots; returns the files or directories written."""


@dataclass(frozen=True, slots=True)
class DataOperation:
    """An operation whose stages every experiment shares, declared in the data ``dvc.yaml``.

    Attributes:
        name: The operation's name.
        work: What each of its stages runs.
        plans: Its stages, in render order.
    """

    name: OperationName
    work: StageWork
    plans: Callable[[LoadedCheckout], tuple[StagePlan, ...]]


@dataclass(frozen=True, slots=True)
class ExperimentOperation:
    """An operation whose stages belong to one experiment, declared in its own ``dvc.yaml``.

    Attributes:
        name: The operation's name.
        work: What each of its stages runs.
        plans: The stages of one experiment, in render order; none when it needs none.
    """

    name: OperationName
    work: StageWork
    plans: Callable[[LoadedCase, LoadedCheckout], tuple[StagePlan, ...]]


type Operation = DataOperation | ExperimentOperation


def work_module(operation: Operation) -> ModuleName:
    """The module of the operation's work function: the root of its stages' code closure."""
    return ModuleName(operation.work.__module__)
