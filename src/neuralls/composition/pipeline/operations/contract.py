"""What an operation is to the pipeline: the stages it plans and the work each of them runs.

An operation module is an adapter. It plans its stages from the loaded configs, and names the
work function (`composition/work`) that ``neuralls stage`` calls with the unit file. The code dep
of its stages is the import closure of that function's module, and for a timed operation of the
thread placement its times are taken under (`code_entries`), so an edit to an adapter, or to
anything only the render uses, never reruns a stage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import assert_never

from neuralls.composition.pipeline.code_closure import ModuleName
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.domain.pipeline.operation import OperationName
from neuralls.domain.pipeline.paths import RepoPath, RootedPath
from neuralls.domain.pipeline.stage import Out, StageName
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import TomlValue
from neuralls.platform.process_threads import apply_threads


class MachineUse(Enum):
    """Whether the outs of an operation's stages depend on the machine that runs them."""

    TIMED = auto()
    """They record times: another machine, another thread count or an edit to how the threads are
    placed reruns them."""
    FREE = auto()
    """They time nothing their outs are compared by."""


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
    """

    name: StageName
    unit: RepoPath
    document: Mapping[str, TomlValue]
    inputs: tuple[RepoPath | RootedPath, ...]
    outs: tuple[PlannedOut, ...]


type StageWork = Callable[[Path, NeurallsSettings], tuple[Path, ...]]
"""Runs the unit file at a path with the machine's roots; returns the files or directories written."""


@dataclass(frozen=True, slots=True)
class DataOperation:
    """An operation whose stages every experiment shares, declared in the data ``dvc.yaml``.

    Attributes:
        name: The operation's name.
        work: What each of its stages runs.
        machine: Whether its stages are timed.
        plans: Its stages, in render order.
    """

    name: OperationName
    work: StageWork
    machine: MachineUse
    plans: Callable[[LoadedCheckout], tuple[StagePlan, ...]]


@dataclass(frozen=True, slots=True)
class ExperimentOperation:
    """An operation whose stages belong to one experiment, declared in its own ``dvc.yaml``.

    Attributes:
        name: The operation's name.
        work: What each of its stages runs.
        machine: Whether its stages are timed.
        plans: The stages of one experiment, in render order; none when it needs none.
    """

    name: OperationName
    work: StageWork
    machine: MachineUse
    plans: Callable[[LoadedCase, LoadedCheckout], tuple[StagePlan, ...]]


type Operation = DataOperation | ExperimentOperation


def code_entries(operation: Operation) -> tuple[ModuleName, ...]:
    """The modules the code closure of the operation's stages starts from.

    They are its work function's module and, when it is timed, the thread placement's: which CPUs
    the threads are pinned to and which pools are capped changes every time a stage takes, but
    ``neuralls stage`` applies it before the work, so no work module imports it.
    """
    work = ModuleName(operation.work.__module__)
    match operation.machine:
        case MachineUse.TIMED:
            return (work, ModuleName(apply_threads.__module__))
        case MachineUse.FREE:
            return (work,)
        case unreachable:
            assert_never(unreachable)
