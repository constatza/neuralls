"""Explicit reference selection: configured, absent or unavailable."""

from __future__ import annotations

from collections.abc import Collection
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


@dataclass(frozen=True, slots=True)
class ReferenceUnavailable:
    """The configured reference has no finished result for the system."""

    name: PreconditionerName
    reason: str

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
    configured: PreconditionerName | None,
    compared: Collection[PreconditionerName],
) -> ReferenceSelection:
    """The reference state of one system, given the methods that have a result for it.

    ``compared`` holds the methods with a stored result for the system. A configured
    reference outside it (never compared, or its method failed) is ``ReferenceUnavailable``
    and never falls back to another method; the selection is configuration, never inferred
    from outcomes.
    """
    if configured is None:
        return NoReferenceConfigured()
    if configured in compared:
        return ConfiguredReference(name=configured)
    rendered = ", ".join(sorted(compared)) if compared else "<none>"
    return ReferenceUnavailable(
        name=configured,
        reason=f"no finished result for this system; methods with one: {rendered}",
    )
