"""The execution environment every timing of a compare method depends on.

A wall time is only comparable with another taken on the same host, device, CPU, thread count
and library build, so a report requires those facts (the `MachineEnvironment`) to agree across its
methods; the code revision may differ between methods and each figure card lists it per method.
A method's result directory records its environment once; reports read it back and cite it in
each figure card. The record and its string codec live here because both the result files and
the figure cards use it, and neither may import the other.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never


class Unreported(StrEnum):
    """A fact the platform could not report, recorded as an explicit value rather than omitted."""

    UNKNOWN = "unknown"


DIRTY_SUFFIX: Final = "-dirty"
"""Appended to a commit, in a revision's text, when the checkout's code differed from it."""

_HEX_DIGITS: Final = frozenset("0123456789abcdef")


class InvalidCommitError(ValueError):
    """Text that is not a git commit: lowercase hexadecimal digits, at least one.

    Attributes:
        text: The text.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        super().__init__(f"{text!r} is not a git commit (lowercase hexadecimal digits)")


def _require_commit(commit: str) -> None:
    if not commit or not set(commit) <= _HEX_DIGITS:
        raise InvalidCommitError(commit)


@dataclass(frozen=True, slots=True)
class CleanRevision:
    """A checkout whose code is exactly its commit.

    Attributes:
        commit: The commit, as ``git rev-parse HEAD`` prints it (or a prefix of it).
    """

    commit: str

    def __post_init__(self) -> None:
        """Require a git commit."""
        _require_commit(self.commit)


@dataclass(frozen=True, slots=True)
class DirtyRevision:
    """A checkout whose code differed from its commit when it ran.

    Attributes:
        commit: The commit the changed checkout was on.
    """

    commit: str

    def __post_init__(self) -> None:
        """Require a git commit."""
        _require_commit(self.commit)


type CheckoutRevision = CleanRevision | DirtyRevision
"""The code a result was computed with: a commit, and whether the checkout's code differed."""


def encode_revision(revision: CheckoutRevision | Unreported) -> str:
    """The revision as text: ``<commit>``, ``<commit>-dirty`` or ``unknown``."""
    match revision:
        case CleanRevision(commit=commit):
            return commit
        case DirtyRevision(commit=commit):
            return f"{commit}{DIRTY_SUFFIX}"
        case Unreported():
            return str(revision)
        case unreachable:
            assert_never(unreachable)


def decode_revision(text: str) -> CheckoutRevision | Unreported:
    """The revision `encode_revision` wrote as ``text``.

    Raises:
        InvalidCommitError: ``text`` is neither ``unknown`` nor a commit, optionally ``-dirty``.
    """
    if text == Unreported.UNKNOWN:
        return Unreported.UNKNOWN
    commit = text.removesuffix(DIRTY_SUFFIX)
    return CleanRevision(commit) if commit == text else DirtyRevision(commit)


@dataclass(frozen=True, slots=True)
class MachineEnvironment:
    """The machine and library build one method was timed on.

    Every fact may be `Unreported`: collection reports what it could read.

    Attributes:
        host: Network name of the host.
        device_name: CUDA device name, or `CPU_DEVICE_NAME` when the solves run on the CPU.
        cpu_model: Host CPU model string.
        cpu_logical_count: Logical CPUs of the host.
        torch_threads: Intra-op thread count torch uses for CPU kernels.
        torch_version: Installed torch version.
        torchalg_version: Installed `torchalg` version.
        python_version: Interpreter version.
        torchalg_revision: Git commit the installed `torchalg` was built from.
    """

    host: str | Unreported
    device_name: str | Unreported
    cpu_model: str | Unreported
    cpu_logical_count: int | Unreported
    torch_threads: int | Unreported
    torch_version: str | Unreported
    torchalg_version: str | Unreported
    python_version: str | Unreported
    torchalg_revision: str | Unreported


@dataclass(frozen=True, slots=True)
class RuntimeEnvironment:
    """Execution environment of one compare method's process.

    Attributes:
        machine: The machine and library build the method was timed on.
        revision: Git revision of the neuralls checkout, dirty when its code had uncommitted
            changes.
    """

    machine: MachineEnvironment
    revision: CheckoutRevision | Unreported


MACHINE_FIELDS = frozenset(
    {
        "host",
        "device",
        "cpu_model",
        "cpu_logical_count",
        "torch_threads",
        "torch_version",
        "torchalg_version",
        "python_version",
        "torchalg_revision",
    }
)
"""The keys `encode_machine` writes."""

REVISION_FIELD = "revision"
"""The key `encode_environment` adds to the machine's."""


def encode_machine(machine: MachineEnvironment) -> dict[str, str]:
    """The machine as stable string fields, one per fact."""
    return {
        "host": str(machine.host),
        "device": str(machine.device_name),
        "cpu_model": str(machine.cpu_model),
        "cpu_logical_count": str(machine.cpu_logical_count),
        "torch_threads": str(machine.torch_threads),
        "torch_version": str(machine.torch_version),
        "torchalg_version": str(machine.torchalg_version),
        "python_version": str(machine.python_version),
        "torchalg_revision": str(machine.torchalg_revision),
    }


def encode_environment(env: RuntimeEnvironment) -> dict[str, str]:
    """The environment as stable string fields: the machine's, plus ``revision``."""
    return {**encode_machine(env.machine), REVISION_FIELD: encode_revision(env.revision)}


class EnvironmentFieldsError(ValueError):
    """Stored environment fields that are not exactly the keys the codec writes.

    Attributes:
        missing: Keys the codec writes that are absent.
        unexpected: Keys present that the codec never writes.
    """

    def __init__(self, missing: frozenset[str], unexpected: frozenset[str]) -> None:
        self.missing = missing
        self.unexpected = unexpected
        super().__init__(
            f"environment fields lack {sorted(missing)} and have unexpected {sorted(unexpected)}"
        )


class EnvironmentCountError(ValueError):
    """A stored count that is neither a non-negative integer nor `Unreported`.

    Attributes:
        key: The field.
        text: Its stored text.
    """

    def __init__(self, key: str, text: str) -> None:
        self.key = key
        self.text = text
        super().__init__(f"environment field {key!r} must be a count or 'unknown', not {text!r}")


def _require_fields(fields: Mapping[str, str], expected: frozenset[str]) -> None:
    present = frozenset(fields)
    if present != expected:
        raise EnvironmentFieldsError(expected - present, present - expected)


def _text(fields: Mapping[str, str], key: str) -> str | Unreported:
    text = fields[key]
    return Unreported.UNKNOWN if text == Unreported.UNKNOWN else text


def _count(fields: Mapping[str, str], key: str) -> int | Unreported:
    text = fields[key]
    if text == Unreported.UNKNOWN:
        return Unreported.UNKNOWN
    if not text.isdecimal():
        raise EnvironmentCountError(key, text)
    return int(text)


def _machine(fields: Mapping[str, str]) -> MachineEnvironment:
    return MachineEnvironment(
        host=_text(fields, "host"),
        device_name=_text(fields, "device"),
        cpu_model=_text(fields, "cpu_model"),
        cpu_logical_count=_count(fields, "cpu_logical_count"),
        torch_threads=_count(fields, "torch_threads"),
        torch_version=_text(fields, "torch_version"),
        torchalg_version=_text(fields, "torchalg_version"),
        python_version=_text(fields, "python_version"),
        torchalg_revision=_text(fields, "torchalg_revision"),
    )


def decode_machine(fields: Mapping[str, str]) -> MachineEnvironment:
    """Rebuild a machine from `encode_machine` fields; only ``"unknown"`` is `Unreported`.

    Raises:
        EnvironmentFieldsError: The keys are not exactly `MACHINE_FIELDS`.
        EnvironmentCountError: A count is neither a non-negative integer nor ``"unknown"``.
    """
    _require_fields(fields, MACHINE_FIELDS)
    return _machine(fields)


def decode_environment(fields: Mapping[str, str]) -> RuntimeEnvironment:
    """Rebuild an environment from `encode_environment` fields; only ``"unknown"`` is `Unreported`.

    Raises:
        EnvironmentFieldsError: The keys are not exactly `MACHINE_FIELDS` and ``revision``.
        EnvironmentCountError: A count is neither a non-negative integer nor ``"unknown"``.
        InvalidCommitError: The revision is not one `encode_revision` writes.
    """
    _require_fields(fields, MACHINE_FIELDS | {REVISION_FIELD})
    return RuntimeEnvironment(_machine(fields), decode_revision(fields[REVISION_FIELD]))
