"""What a published method run holds: params, metrics and artifacts, read from its result directory."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

from neuralls.domain.solver.models.benchmark_events import (
    MeasuredPeakMemory,
    SetupFailed,
    SolveFailed,
    UnknownPeakMemory,
)
from neuralls.domain.solver.models.cost import (
    Known,
    MeasuredFit,
    NotApplicable,
    Unavailable,
    recorded_seconds,
)
from neuralls.domain.solver.reporting.event_frames import decode_setup_frame, decode_solve_frame
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.methods_file import ListedCompleted, ListedResult
from neuralls.platform.reporting.stored_benchmark import CompletedResult
from neuralls.platform.storage.facts_codec import encode_method_parameters
from neuralls.shared.runtime_environment import encode_environment

METHOD_ARTIFACT_DIR: Final = "method_workload"
"""Artifact directory of a method run holding every file of its result directory."""

METHOD_PHASE: Final = "comparison_method"
"""Phase tag of a method run, a direct child of its compare session."""

RESULT_DIGEST_TAG: Final = "neuralls.result_digest"
"""Method-run tag holding the content digest of the result directory it was published from."""

RESULT_PATH_TAG: Final = "neuralls.result_path"
"""Method-run tag holding that result directory, relative to the checkout."""

WORKLOAD_OUTCOME_TAG: Final = "workload_outcome"
"""Method-run tag holding how the workload ended, a `WorkloadOutcome`."""

ENVIRONMENT_PARAM_PREFIX: Final = "env."
"""Prefix of the params that hold the environment a method was timed in."""


class WorkloadOutcome(StrEnum):
    """How a method's workload ended, as its run's ``workload_outcome`` tag states it."""

    COMPLETED = "completed"
    COMPLETED_WITH_FAILURES = "completed_with_failures"
    """The method completed, and some setups or solves of its workload failed."""
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class CompletedRunRecord:
    """What a completed method's run holds, decoded from its result before any write.

    Attributes:
        outcome: `COMPLETED`, or `COMPLETED_WITH_FAILURES` when a setup or a solve failed.
        params: The method's identity, configured facts and environment.
        metrics: Its counts, workload sums, failure counts and offline seconds.
    """

    outcome: WorkloadOutcome
    params: Mapping[str, str]
    metrics: Mapping[str, float]


def method_tags(listed: ListedResult, outcome: WorkloadOutcome) -> dict[str, str]:
    """The tags of a method run: its phase, method, outcome and the result it was read from."""
    return {
        "phase": METHOD_PHASE,
        "method_id": str(listed.method),
        RESULT_DIGEST_TAG: str(listed.digest),
        RESULT_PATH_TAG: listed.path.as_posix(),
        WORKLOAD_OUTCOME_TAG: outcome.value,
    }


def failure_tags(failed: MethodFailed) -> dict[str, str]:
    """Where and why a method failed, as the ``failure.*`` tags of its run."""
    context = failed.context
    return {
        "failure.scope": "matrix",
        "failure.phase": context.phase.value,
        "failure.method": str(context.method),
        "failure.dataset": str(context.dataset),
        "failure.matrix_id": str(int(context.matrix_id)),
        "failure.exception_type": failed.exception_type,
    }


def completed_run_record(result: CompletedResult, listed: ListedCompleted) -> CompletedRunRecord:
    """The outcome, params and metrics of a completed method's run."""
    setup_events = decode_setup_frame(result.method.setup_events)
    attempts = decode_solve_frame(result.method.solve_attempts)
    n_setup_failed = sum(isinstance(event.outcome, SetupFailed) for event in setup_events)
    n_solve_failed = sum(isinstance(attempt.outcome, SolveFailed) for attempt in attempts)
    outcome = (
        WorkloadOutcome.COMPLETED_WITH_FAILURES
        if n_setup_failed or n_solve_failed
        else WorkloadOutcome.COMPLETED
    )
    metrics = {
        **_workload_metrics(result),
        "n_setup_failed": float(n_setup_failed),
        "n_solve_failed": float(n_solve_failed),
        "iterations_total": float(sum(attempt.outcome.iterations for attempt in attempts)),
        **_offline_metrics(result, listed),
    }
    return CompletedRunRecord(outcome, _method_params(result), metrics)


def _method_params(result: CompletedResult) -> dict[str, str]:
    """The method's identity, every configured fact and its environment, as run params."""
    method = result.method
    environment = encode_environment(result.environment)
    return {
        "method_id": str(method.name),
        "method_config_digest": str(method.config_digest),
        **encode_method_parameters(method.presentation.prepared),
        **{f"{ENVIRONMENT_PARAM_PREFIX}{key}": value for key, value in environment.items()},
    }


def _workload_metrics(result: CompletedResult) -> dict[str, float]:
    """The summary's counts, success rate, workload sums and peak memory.

    The success rate is logged only when the method planned a system: with none it has no
    value, and a zero would read as every solve failing.
    """
    totals = result.totals
    metrics = {
        "n_planned_rhs": float(totals.n_planned_rhs),
        "n_attempted_rhs": float(totals.n_attempted_rhs),
        "n_converged": float(totals.n_converged),
        "workload_setup_s": totals.workload_setup_s,
        "workload_setup_amortized_s": totals.workload_setup_amortized_s,
        "workload_solve_s": totals.workload_solve_s,
        "workload_online_s": totals.workload_online_s,
        "workload_online_amortized_s": totals.workload_online_amortized_s,
    }
    if totals.n_planned_rhs:
        metrics["success_rate"] = totals.n_converged / totals.n_planned_rhs
    match totals.peak_memory:
        case MeasuredPeakMemory(bytes=peak):
            metrics["workload_peak_memory_bytes"] = float(peak)
        case UnknownPeakMemory():
            pass
        case unreachable:
            assert_never(unreachable)
    return metrics


def _offline_metrics(result: CompletedResult, listed: ListedCompleted) -> dict[str, float]:
    """The fit's seconds, and the generation and offline seconds the report charged.

    Each is logged only when known: an unavailable or inapplicable stage has no number, and
    ``methods.toml`` states which it is.
    """
    stages = {
        "generation_s": recorded_seconds(listed.generation),
        "offline_s": recorded_seconds(listed.offline),
    }
    match result.method.fit:
        case MeasuredFit(cost=cost) | (Known() as cost):
            stages["fit_s"] = cost.wall_time_seconds
        case NotApplicable() | Unavailable():
            pass
        case unreachable:
            assert_never(unreachable)
    return {key: seconds for key, seconds in stages.items() if seconds is not None}
