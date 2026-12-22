"""What a published method run holds: params, metrics and artifacts, read from its result directory."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Final, assert_never

from neuralls.domain.solver.models.benchmark_events import SetupFailed, SolveFailed
from neuralls.domain.solver.models.cost import MeasuredFit, NotApplicable, Unavailable
from neuralls.domain.solver.reporting.event_frames import decode_setup_frame, decode_solve_frame
from neuralls.platform.reporting.benchmark_events import MethodBenchmarkArtifacts
from neuralls.platform.reporting.method_outcome import MethodFailed, OutcomeTable
from neuralls.platform.reporting.report_sink import ListedResult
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
"""Method-run tag holding how the workload ended, ``completed`` or ``failed``."""

ENVIRONMENT_PARAM_PREFIX: Final = "env."
"""Prefix of the params that hold the environment a method was timed in."""

WORKLOAD_COST_KEYS: Final = (
    "workload_setup_s",
    "workload_setup_amortized_s",
    "workload_solve_s",
    "workload_online_s",
    "workload_online_amortized_s",
)
"""The metric keys of the workload sums, each read from the summary's ``[online]`` field of its name."""


def method_tags(listed: ListedResult, outcome: OutcomeTable) -> dict[str, str]:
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


def method_params(result: CompletedResult) -> dict[str, str]:
    """The method's identity, every configured fact and its environment, as run params."""
    method = result.method
    environment = encode_environment(result.environment)
    return {
        "method_id": str(method.name),
        "method_config_digest": str(method.config_digest),
        **encode_method_parameters(method.presentation.prepared),
        **{f"{ENVIRONMENT_PARAM_PREFIX}{key}": value for key, value in environment.items()},
    }


def method_metrics(directory: Path, result: CompletedResult) -> dict[str, float]:
    """The searchable scalars of a completed method: counts, workload sums, failures and fit.

    Counts, sums and the peak memory are the summary's own; failure counts and the iteration
    total are counted from the event tables. The fit's seconds are logged only when measured.
    """
    summary = tomllib.loads(
        (directory / MethodBenchmarkArtifacts().summary).read_text(encoding="utf-8")
    )
    counts, online, memory = summary["counts"], summary["online"], summary["memory"]
    setup_events = decode_setup_frame(result.method.setup_events)
    attempts = decode_solve_frame(result.method.solve_attempts)
    planned = int(counts["planned_rhs"])
    converged = int(counts["converged"])
    metrics = {
        "n_planned_rhs": float(planned),
        "n_attempted_rhs": float(counts["attempted_rhs"]),
        "n_converged": float(converged),
        "success_rate": converged / planned if planned else 0.0,
        **{key: float(online[key]) for key in WORKLOAD_COST_KEYS},
        "n_setup_failed": float(sum(isinstance(e.outcome, SetupFailed) for e in setup_events)),
        "n_solve_failed": float(sum(isinstance(a.outcome, SolveFailed) for a in attempts)),
        "iterations_total": float(sum(attempt.outcome.iterations for attempt in attempts)),
    }
    if "peak_bytes" in memory:
        metrics["workload_peak_memory_bytes"] = float(memory["peak_bytes"])
    match result.method.fit:
        case MeasuredFit(cost=cost):
            metrics["fit_s"] = cost.wall_time_seconds
        case NotApplicable() | Unavailable():
            pass
        case unreachable:
            assert_never(unreachable)
    return metrics
