"""Builders of the system provenance, dataset presentations and summary a method workload persists."""

from __future__ import annotations

from collections.abc import Mapping

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.benchmark_events import SystemTag
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.domain.solver.models.workload import MethodWorkload, MethodWorkloadSummary
from neuralls.domain.solver.reporting.aggregation import summarize_method_workload
from neuralls.shared.system_scaling import GershgorinScaling, NoScaling, RhsScaling
from neuralls.shared.types import DatasetId

SOLVER_CONTEXT = SolverTimingContext(
    rtol=1e-6,
    atol=1e-10,
    max_iterations=20,
    stopping_criterion="residual_norm",
    m_max=5,
    reference_precision_margin=10.0,
    timing_repeats=3,
    timing_warmup=1,
    timing_statistic="median",
    system_scaling=GershgorinScaling(),
    rhs_scaling=RhsScaling.NONE,
)


UNSCALED_CONTEXT = SolverTimingContext(
    rtol=1e-6,
    atol=1e-14,
    max_iterations=20,
    stopping_criterion="residual_norm",
    m_max=5,
    reference_precision_margin=2.0,
    timing_repeats=1,
    timing_warmup=0,
    timing_statistic="median",
    system_scaling=NoScaling(),
    rhs_scaling=RhsScaling.NONE,
)


def provenance_for(planned: tuple[SystemTag, ...]) -> tuple[SystemProvenance, ...]:
    """Provenance of every planned system under one solver context."""
    return tuple(SystemProvenance(tag, SOLVER_CONTEXT) for tag in planned)


def datasets_for(
    planned: tuple[SystemTag, ...], presentation: DatasetPresentation
) -> Mapping[DatasetId, DatasetPresentation]:
    """The one dataset presentation for every dataset a workload ran on."""
    return {tag.dataset: presentation for tag in planned}


def workload_summary(workload: MethodWorkload) -> MethodWorkloadSummary:
    """The canonical summary of ``workload``'s events."""
    return summarize_method_workload(
        workload.method,
        workload.planned,
        workload.setup_events,
        workload.solve_attempts,
        workload.workload_peak_memory,
    )
