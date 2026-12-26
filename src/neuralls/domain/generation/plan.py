"""Count-based generation strategy plan parsing.

This module replaces percentage-based mixing with explicit sample counts.
Each strategy specifies either:
  - samples > 0: Exact count
  - samples = -1: All available (for archives)
  - samples = 0: Skip this strategy
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from neuralls.shared.types import GenerationStrategyKind

_RHS_ARCHIVE = "rhs_archive"
_SOLUTION_ARCHIVE = "solution_archive"


def canonicalize_strategy_name(raw_name: str) -> str:
    """Normalize strategy identifiers while preserving legacy aliases.

    Args:
        raw_name: Strategy name from config (e.g., "rhs-archive", "RHS_ARCHIVE")

    Returns:
        Canonical name (e.g., "rhs_archive")

    Examples:
        >>> canonicalize_strategy_name("rhs-archive")
        'rhs_archive'
        >>> canonicalize_strategy_name("solution_bank")
        'solution_archive'
    """
    normalized = raw_name.strip().lower().replace("-", "_")

    if normalized in {"rhs_bank", "rhs_repository"}:
        return _RHS_ARCHIVE
    if normalized in {"solution_bank", "solution_repository"}:
        return _SOLUTION_ARCHIVE

    return normalized


def canonicalize_strategy_kind(raw_name: str) -> GenerationStrategyKind:
    """Normalize a raw strategy identifier into the internal enum."""
    normalized = canonicalize_strategy_name(raw_name)
    try:
        return GenerationStrategyKind(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported generation strategy '{raw_name}'.") from exc


@dataclass(frozen=True, slots=True)
class StrategySpec:
    """Immutable specification for a single generation strategy.

    Attributes:
        raw_name: Original name from config
        canonical_name: Normalized name for registry lookup
        samples: Sample count (>0 exact, -1 all, 0 skip)
        options: Additional strategy-specific parameters
    """

    raw_name: str
    kind: GenerationStrategyKind
    samples: int
    options: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Validate count constraints."""
        if self.samples < -1:
            raise ValueError(
                f"Strategy '{self.raw_name}' has invalid samples count: {self.samples}. "
                f"Must be -1 (all), 0 (skip), or positive integer."
            )


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    """Parsed count-based generation plan.

    Attributes:
        strategies: Mapping of canonical_name -> StrategySpec

    Properties:
        rhs_archive: RHS archive strategy (if present)
        solution_archive: Solution archive strategy (if present)
        synthetic: All non-archive strategies
    """

    strategies: Mapping[GenerationStrategyKind, StrategySpec]

    def __post_init__(self) -> None:
        """Validate plan has at least one strategy with samples > 0."""
        if not self.strategies:
            raise ValueError("At least one generation strategy must be configured")

        active_strategies = [spec for spec in self.strategies.values() if spec.samples != 0]
        if not active_strategies:
            raise ValueError("At least one strategy must have samples > 0 or samples = -1")

    @property
    def rhs_archive(self) -> StrategySpec | None:
        """Get RHS archive strategy if present."""
        return self.strategies.get(GenerationStrategyKind.RHS_ARCHIVE)

    @property
    def solution_archive(self) -> StrategySpec | None:
        """Get solution archive strategy if present."""
        return self.strategies.get(GenerationStrategyKind.SOLUTION_ARCHIVE)

    @property
    def synthetic(self) -> Mapping[str, StrategySpec]:
        """Get all synthetic (non-archive) strategies."""
        excluded = {_RHS_ARCHIVE, _SOLUTION_ARCHIVE}
        return {name: spec for name, spec in self.strategies.items() if name not in excluded}


def _merge_specs(existing: StrategySpec, incoming: StrategySpec) -> StrategySpec:
    """Merge two specs with the same canonical name.

    Counts add unless either is -1 (all); options merge with incoming winning.
    """
    if existing.samples == -1 or incoming.samples == -1:
        merged_samples = -1
    elif existing.samples > 0 and incoming.samples > 0:
        merged_samples = existing.samples + incoming.samples
    else:
        merged_samples = max(existing.samples, incoming.samples)

    return StrategySpec(
        raw_name=incoming.raw_name,
        kind=existing.kind,
        samples=merged_samples,
        options={**existing.options, **incoming.options},
    )


def plan_from_specs(specs: Sequence[StrategySpec]) -> GenerationPlan:
    """Build a GenerationPlan from pre-validated StrategySpec objects.

    Duplicate canonical names are merged: counts add, options override.

    Args:
        specs: Sequence of strategy specs (already canonicalized).

    Returns:
        GenerationPlan with all strategies merged.

    Raises:
        ValueError: If no active strategies remain after merging.
    """
    aggregated: dict[GenerationStrategyKind, StrategySpec] = {}
    for spec in specs:
        existing = aggregated.get(spec.kind)
        aggregated[spec.kind] = _merge_specs(existing, spec) if existing else spec
    return GenerationPlan(strategies=aggregated)


__all__ = [
    "GenerationPlan",
    "StrategySpec",
    "canonicalize_strategy_name",
    "plan_from_specs",
]
