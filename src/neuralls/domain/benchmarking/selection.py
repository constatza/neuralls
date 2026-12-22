"""Explicit reference selection: configured, absent or unavailable."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from neuralls.shared.types import PreconditionerName


@dataclass(frozen=True, slots=True)
class ConfiguredReference:
    """A reference explicitly named by comparison configuration."""

    name: PreconditionerName

    @property
    def reference(self) -> PreconditionerName:
        """Compatibility spelling for consumers that call it a reference."""
        return self.name

    @property
    def preconditioner(self) -> PreconditionerName:
        """The selected method name."""
        return self.name


@dataclass(frozen=True, slots=True)
class NoReferenceConfigured:
    """No reference was requested; paired comparisons are intentionally empty."""


type ReferenceSetting = ConfiguredReference | NoReferenceConfigured
"""What the report settings ask for, before any session is read."""


@dataclass(frozen=True, slots=True)
class ReferenceFailed:
    """The reference's result records a failure (its outcome is ``[failed]``).

    Attributes:
        exception_type: The class name of the exception that stopped it, as its outcome
            records it.
        reason: The exception's message, as its outcome records it.
    """

    exception_type: str
    reason: str


@dataclass(frozen=True, slots=True)
class ReferenceNotRun:
    """The reference has no result directory, or its result never planned the system."""


type ReferenceUnavailableCause = ReferenceFailed | ReferenceNotRun
"""Why a configured reference has no result for a system."""


@dataclass(frozen=True, slots=True)
class ReferenceUnavailable:
    """The configured reference has no completed result for the system."""

    name: PreconditionerName
    cause: ReferenceUnavailableCause

    @property
    def reference(self) -> PreconditionerName:
        """Compatibility spelling for consumers that call it a reference."""
        return self.name

    @property
    def preconditioner(self) -> PreconditionerName:
        """The unavailable method name."""
        return self.name


type ReferenceSelection = ConfiguredReference | NoReferenceConfigured | ReferenceUnavailable


def resolve_reference_selection(
    setting: ReferenceSetting,
    compared: Collection[PreconditionerName],
    failed: Mapping[PreconditionerName, ReferenceFailed],
) -> ReferenceSelection:
    """The reference state of one system, given the methods that have a result for it.

    ``compared`` holds the methods whose completed result planned the system; ``failed`` maps
    each method whose result records a failure to that failure. A configured reference outside
    ``compared`` is ``ReferenceUnavailable`` and never falls back to another method; the
    selection is configuration, never inferred from outcomes. A reference whose setup failed
    or whose solve diverged on the system still planned it, so it stays configured there and
    its pairs are censored.
    """
    match setting:
        case NoReferenceConfigured():
            return setting
        case ConfiguredReference(name=name) if name in compared:
            return setting
        case ConfiguredReference(name=name) if name in failed:
            return ReferenceUnavailable(name, failed[name])
        case ConfiguredReference(name=name):
            return ReferenceUnavailable(name, ReferenceNotRun())
