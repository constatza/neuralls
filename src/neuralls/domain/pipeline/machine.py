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
from typing import Final, assert_never

from neuralls.domain.pipeline.paths import DataRoot
from neuralls.shared.digest import Json
from neuralls.shared.runtime_environment import Unreported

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


@dataclass(frozen=True, slots=True)
class MachineRoots:
    """The machine's three data roots, each as ``dvc.yaml`` reads it: forward slashes.

    A UNC share reads ``//host/share/...``, the spelling DVC keeps unchanged in its lock.

    Attributes:
        raw: The raw root.
        processed: The processed root.
        output: The output root.
    """

    raw: str
    processed: str
    output: str

    def spelling(self, root: DataRoot) -> str:
        """The spelling of ``root``."""
        match root:
            case DataRoot.RAW:
                return self.raw
            case DataRoot.PROCESSED:
                return self.processed
            case DataRoot.OUTPUT:
                return self.output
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
        device: CUDA device name, or ``cpu`` when no GPU is visible.

    Raises:
        InvalidThreadCountError: ``threads`` is below one.
    """

    host: str | Unreported
    cpu_model: str | Unreported
    cpu_logical_count: int | Unreported
    threads: int
    device: str

    def __post_init__(self) -> None:
        """Reject a thread count below one."""
        if self.threads < 1:
            raise InvalidThreadCountError(self.threads)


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
    profile: str
    machine: str


def root_mismatches(profile: MachineRoots, machine: MachineRoots) -> tuple[RootMismatch, ...]:
    """Every data root the two spell differently, in `DataRoot` order."""
    return tuple(
        RootMismatch(root, profile.spelling(root), machine.spelling(root))
        for root in DataRoot
        if profile.spelling(root) != machine.spelling(root)
    )


def _fact(value: str | int) -> Json:
    """A fact as plain YAML data: an `Unreported` marker as its text."""
    match value:
        case Unreported():
            return value.value
        case _:
            return value


def machine_document(machine_vars: MachineVars) -> Mapping[str, Json]:
    """The ``pipeline/machine.yaml`` document, as plain data for a YAML writer."""
    facts = machine_vars.machine
    return {
        ROOTS_KEY: {root.value: machine_vars.roots.spelling(root) for root in DataRoot},
        MACHINE_KEY: {
            "host": _fact(facts.host),
            "cpu_model": _fact(facts.cpu_model),
            "cpu_logical_count": _fact(facts.cpu_logical_count),
            "threads": facts.threads,
            "device": facts.device,
        },
    }
