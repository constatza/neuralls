"""Ports owned by the solver domain for cross-cutting comparison concerns.

Kept separate from ``domain/inference_ports.py`` (a different, unrelated
port for batch inference) — this module is solver/comparison-specific.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from neuralls.domain.solver.models.workload import MethodWorkload, MethodWorkloadSummary


@runtime_checkable
class BenchmarkMethodSink(Protocol):
    """Persist one completed method workload after it has been reduced.

    Implementations write into the one method result they are bound to; the caller
    chooses where that is. Raw events and the reduced scalars are written together,
    after aggregation, so a partial workload is never persisted.
    """

    def record_method(
        self,
        workload: MethodWorkload,
        summary: MethodWorkloadSummary,
    ) -> None:
        """Persist canonical events and selected post-aggregation scalars."""
        ...
