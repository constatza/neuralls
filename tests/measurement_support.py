"""Placeholder measurements and a solve-attempt builder for tests that do not exercise them."""

from __future__ import annotations

from neuralls.domain.solver.models.benchmark_events import (
    ExactReference,
    ExactSolutionUnavailable,
    PeakMemory,
    ResidualMeasurement,
    SolveAttempt,
    SolveConverged,
    SolveOutcome,
    SystemTag,
    UnknownPeakMemory,
    UnmeasuredResidual,
)
from neuralls.domain.solver.models.cost import NotApplicable, OfflineStages
from neuralls.shared.device import SingleRun
from neuralls.shared.types import ComputeDevice, PreconditionerName, SetupEventId

NO_OFFLINE_COST = OfflineStages(generation=NotApplicable(), fit=NotApplicable())
"""A method with nothing to generate or fit: its full cost is its online cost."""
SINGLE_RUN = SingleRun()
"""Repeat agreement of a solve timed once."""
NO_RESIDUAL = UnmeasuredResidual()
NO_REFERENCE = ExactSolutionUnavailable("not computed")
"""What ``compute_reference_solution`` returns when a test stubs the reference solve out."""
CONVERGED = SolveConverged(iterations=1, final_relative_residual=1e-8)
UNKNOWN_MEMORY = UnknownPeakMemory()


def attempt_for(
    tag: SystemTag,
    method: PreconditionerName,
    setup_event_id: SetupEventId,
    *,
    solve_s: float = 1.0,
    samples_s: tuple[float, ...] | None = None,
    outcome: SolveOutcome = CONVERGED,
    peak_memory: PeakMemory = UNKNOWN_MEMORY,
    residual: ResidualMeasurement = NO_RESIDUAL,
    exact_reference: ExactReference = NO_REFERENCE,
) -> SolveAttempt:
    """The CPU solve attempt of ``method`` on the system ``tag``, timed once unless ``samples_s``."""
    return SolveAttempt(
        setup_event_id=setup_event_id,
        system_id=tag.system_id,
        dataset=tag.dataset,
        recipe=tag.recipe,
        matrix_id=tag.matrix_id,
        rhs_ordinal=tag.rhs_ordinal,
        method=method,
        solve_s=solve_s,
        samples_s=samples_s if samples_s is not None else (solve_s,),
        peak_memory=peak_memory,
        outcome=outcome,
        residual=residual,
        exact_reference=exact_reference,
        repeats=SINGLE_RUN,
        solve_device=ComputeDevice.CPU,
    )
