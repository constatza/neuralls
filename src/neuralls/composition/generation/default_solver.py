"""The solver dataset generation runs, apart from the stores a comparison and a report share."""

from __future__ import annotations

from neuralls.composition.solvers import solve_pcg_block
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable


def make_solver() -> FinalIterateSolverCallable:
    """The default final-iterate CG solver of the ``residuals``/``cg_errors`` strategies.

    It runs torchalg PCG in this process, one batched solve per block of right-hand sides,
    keeping only the final iterate (``composition/solvers/README.md`` gives the measurements).
    """
    return solve_pcg_block
