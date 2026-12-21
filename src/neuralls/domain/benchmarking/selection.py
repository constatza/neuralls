"""Explicit reference selection: configured, absent or unavailable."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from neuralls.shared.types import PreconditionerName, RunId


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
class ReferenceRunFailed:
    """The reference's method run of the session did not finish (failed, killed or crashed)."""

    run_id: RunId


@dataclass(frozen=True, slots=True)
class ReferenceNotRun:
    """The reference's method run finished but never planned the system."""


type ReferenceUnavailableCause = ReferenceRunFailed | ReferenceNotRun
"""Why a configured reference has no result for a system."""


@dataclass(frozen=True, slots=True)
class ReferenceUnavailable:
    """The configured reference has no finished result for the system.

    A method that compare skipped for a system while resolving it (an unresolved checkpoint,
    say) planned no run there, so that skip reads as ``ReferenceNotRun``; its cause is only in
    the compare log, since the session stores no record of a resolution-time skip.
    """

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
    unfinished: Mapping[PreconditionerName, RunId],
) -> ReferenceSelection:
    """The reference state of one system, given the methods that have a result for it.

    ``compared`` holds the methods whose FINISHED run planned the system; ``unfinished`` maps
    each method whose run did not finish to that run. A configured reference outside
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
        case ConfiguredReference(name=name) if name in unfinished:
            return ReferenceUnavailable(name, ReferenceRunFailed(unfinished[name]))
        case ConfiguredReference(name=name):
            return ReferenceUnavailable(name, ReferenceNotRun())
