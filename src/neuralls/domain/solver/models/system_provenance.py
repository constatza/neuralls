"""The conditions under which one planned system was solved."""

from __future__ import annotations

from dataclasses import dataclass

from neuralls.domain.solver.models.benchmark_events import SystemTag
from neuralls.domain.solver.models.group_presentation import SolverTimingContext


@dataclass(frozen=True, slots=True)
class SystemProvenance:
    """A planned system with the solver settings it was timed under.

    Persisted with the raw events because a case config edited later would describe
    different numerics than the ones timed.
    """

    tag: SystemTag
    solver: SolverTimingContext
