"""The machine vars file: one machine's data roots and the facts its timings depend on.

``dvc.yaml`` is committed and identical on every machine, so what differs between machines
lives in the git-ignored ``pipeline/machine.yaml``: the data roots every ``${roots.<root>}``
interpolates, and the machine facts a timed stage declares as params, so a timing taken on
other hardware or with another thread count reruns. The facts leave out the code revision
and library versions, which the code deps and ``pipeline/runtime-versions.toml`` cover.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath
from typing import Final, assert_never

from neuralls.domain.pipeline.paths import DataRoot
from neuralls.shared.digest import Json

ROOTS_KEY: Final = "roots"
MACHINE_KEY: Final = "machine"
"""The key of the machine facts; a timed stage's params dep names it."""


class InvalidThreadCountError(ValueError):
    """A thread count below one.

    Attributes:
        threads: The rejected count.
    """

    def __init__(self, threads: int) -> None:
        super().__init__(f"A stage runs on at least one thread, not {threads}.")
        self.threads = threads


class MachineFact(StrEnum):
    """A machine fact the platform detects; its value is its key in the vars file.

    The thread count is not one: a stage applies the file's count rather than detecting it.
    """

    HOST = "host"
    CPU_MODEL = "cpu_model"
    CPU_LOGICAL_COUNT = "cpu_logical_count"
    DEVICE = "device"


class UnreportedMachineFactError(ValueError):
    """The platform reports no value for a machine fact.

    A timing is keyed on every fact, so a machine whose fact is unknown would share its key
    with every other machine whose fact is unknown.

    Attributes:
        fact: The unreported fact.
    """

    def __init__(self, fact: MachineFact) -> None:
        super().__init__(
            f"This machine reports no {fact.value}, which every timed stage depends on."
        )
        self.fact = fact


class InvalidRootSpellingError(ValueError):
    """A data root spelled with a backslash, or not at all.

    Attributes:
        text: The rejected spelling.
    """

    def __init__(self, text: str) -> None:
        super().__init__(
            f"Data root {text!r} is not spelled with forward slashes only, as dvc.yaml reads it."
        )
        self.text = text


_WINDOWS_SEPARATOR = "\\"


@dataclass(frozen=True, slots=True)
class RootSpelling:
    """One data root as ``dvc.yaml`` reads it: non-empty, forward slashes only.

    A UNC share reads ``//host/share/...``, the spelling DVC keeps unchanged in its lock.

    Attributes:
        text: The spelling.

    Raises:
        InvalidRootSpellingError: ``text`` is empty or holds a backslash.
    """

    text: str

    def __post_init__(self) -> None:
        """Reject an empty or backslashed spelling."""
        if not self.text or _WINDOWS_SEPARATOR in self.text:
            raise InvalidRootSpellingError(self.text)

    @classmethod
    def of(cls, path: PurePath) -> RootSpelling:
        """The spelling of ``path``: its POSIX form, a UNC share as ``//host/share``."""
        return cls(path.as_posix())


@dataclass(frozen=True, slots=True)
class MachineRoots:
    """The machine's data roots, each as ``dvc.yaml`` reads it.

    Attributes:
        raw: The raw root.
        processed: The processed root.
        output: The output root.
        archive: The write-once checkpoint archive root.
    """

    raw: RootSpelling
    processed: RootSpelling
    output: RootSpelling
    archive: RootSpelling

    def spelling(self, root: DataRoot) -> RootSpelling:
        """The spelling of ``root``."""
        match root:
            case DataRoot.RAW:
                return self.raw
            case DataRoot.PROCESSED:
                return self.processed
            case DataRoot.OUTPUT:
                return self.output
            case DataRoot.ARCHIVE:
                return self.archive
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class MachineFacts:
    """What a timing depends on besides code and library versions.

    Attributes:
        host: The host name.
        cpu_model: The CPU model string.
        cpu_logical_count: Logical CPUs of the host.
        threads: Threads every stage runs with, at least one.
        device: The device the machine's timed stages run on: its CUDA device name, or
            ``cpu`` when no GPU is visible.

    Raises:
        InvalidThreadCountError: ``threads`` is below one.
    """

    host: str
    cpu_model: str
    cpu_logical_count: int
    threads: int
    device: str

    def __post_init__(self) -> None:
        """Reject a thread count below one."""
        if self.threads < 1:
            raise InvalidThreadCountError(self.threads)

    def detected(self, fact: MachineFact) -> str | int:
        """The value of the detected ``fact``."""
        match fact:
            case MachineFact.HOST:
                return self.host
            case MachineFact.CPU_MODEL:
                return self.cpu_model
            case MachineFact.CPU_LOGICAL_COUNT:
                return self.cpu_logical_count
            case MachineFact.DEVICE:
                return self.device
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class MachineVars:
    """The whole ``pipeline/machine.yaml``.

    Attributes:
        roots: The data roots.
        machine: The machine facts.
    """

    roots: MachineRoots
    machine: MachineFacts


@dataclass(frozen=True, slots=True)
class RootMismatch:
    """One data root spelled differently by the profile and by the machine vars file.

    Attributes:
        root: The data root.
        profile: The profile's spelling.
        machine: The machine vars file's spelling.
    """

    root: DataRoot
    profile: RootSpelling
    machine: RootSpelling


def root_mismatches(profile: MachineRoots, machine: MachineRoots) -> tuple[RootMismatch, ...]:
    """Every data root the two spell differently, in `DataRoot` order."""
    return tuple(
        RootMismatch(root, profile.spelling(root), machine.spelling(root))
        for root in DataRoot
        if profile.spelling(root) != machine.spelling(root)
    )


@dataclass(frozen=True, slots=True)
class FactMismatch:
    """One detected fact that differs between the machine vars file and the running machine.

    Attributes:
        fact: The fact.
        recorded: Its value in the machine vars file.
        live: Its value on the machine the stage runs on.
    """

    fact: MachineFact
    recorded: str | int
    live: str | int


def fact_mismatches(recorded: MachineFacts, live: MachineFacts) -> tuple[FactMismatch, ...]:
    """Every detected fact the two differ in, in `MachineFact` order."""
    return tuple(
        FactMismatch(fact, recorded.detected(fact), live.detected(fact))
        for fact in MachineFact
        if recorded.detected(fact) != live.detected(fact)
    )


def machine_document(machine_vars: MachineVars) -> Mapping[str, Json]:
    """The ``pipeline/machine.yaml`` document, as plain data for a YAML writer."""
    facts = machine_vars.machine
    return {
        ROOTS_KEY: {root.value: machine_vars.roots.spelling(root).text for root in DataRoot},
        MACHINE_KEY: {
            MachineFact.HOST.value: facts.host,
            MachineFact.CPU_MODEL.value: facts.cpu_model,
            MachineFact.CPU_LOGICAL_COUNT.value: facts.cpu_logical_count,
            "threads": facts.threads,
            MachineFact.DEVICE.value: facts.device,
        },
    }
