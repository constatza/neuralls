"""The prepared state of a compare unit: every planned system, resolved and described."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from neuralls.composition.comparison.method_data_origin import MethodDataOrigin
from neuralls.composition.comparison.models import PlannedSystem
from neuralls.composition.generation.ports import GenerationTimings
from neuralls.domain.presentation.methods import PreparedComparisonPresentation
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import ComparisonRegistryEntry
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.config.settings import NeurallsSettings


@dataclass(frozen=True, slots=True)
class PreparedComparisonExecution:
    """One planned system, resolved and described, ready to execute.

    The presentation must describe exactly the system's methods, in order.
    """

    cfg: ComparisonConfig
    planned: PlannedSystem
    origins_by_method: Mapping[str, MethodDataOrigin]
    settings: NeurallsSettings
    presentation: PreparedComparisonPresentation
    """The validated scientific presentation of every method; execution requires it."""

    def __post_init__(self) -> None:
        """Require the origins and the presentation to describe this system's own methods."""
        spec_names = tuple(spec.name for spec in self.specs)
        if set(self.origins_by_method) != set(spec_names) or len(spec_names) != len(
            self.origins_by_method
        ):
            raise ValueError("method origins must match the specs")
        object.__setattr__(
            self, "origins_by_method", MappingProxyType(dict(self.origins_by_method))
        )
        method_ids = tuple(method.method_id for method in self.presentation.methods)
        if method_ids != spec_names:
            raise ValueError(
                f"presentation methods {method_ids!r} differ from the specs "
                f"{spec_names!r}; they must be the same methods in the same order"
            )

    @property
    def specs(self) -> tuple[PreconditionerConfig, ...]:
        """The methods this system solves with, declared and assignment-generated."""
        return self.cfg.preconditioners

    @property
    def entry(self) -> ComparisonRegistryEntry:
        """The planned system's concrete registry entry."""
        return self.planned.entry


@dataclass(frozen=True, slots=True)
class PreparedComparisonBatch:
    """Every planned system of a compare unit, resolved and described; nothing has run.

    Execution accepts only this type, so an unvalidated cohort cannot reach a numerical
    kernel. ``items`` are in plan order; ``generation_timings`` holds the kept generation
    timing of every dataset a method's fit reads.
    """

    items: tuple[PreparedComparisonExecution, ...]
    generation_timings: GenerationTimings
