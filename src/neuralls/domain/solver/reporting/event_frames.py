"""Normalized Polars serialization of canonical benchmark events."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from typing import assert_never

import polars as pl

from neuralls.domain.solver.models.benchmark_events import (
    ExactReference,
    ExactSolutionSolved,
    ExactSolutionUnavailable,
    MatrixSetupEvent,
    MeasuredPeakMemory,
    MeasuredResidual,
    PeakMemory,
    ResidualMeasurement,
    SetupCompleted,
    SetupFailed,
    SetupOutcome,
    SolveAttempt,
    SolveConverged,
    SolveFailed,
    SolveOutcome,
    SystemTag,
    UnknownPeakMemory,
    UnmeasuredResidual,
)
from neuralls.domain.solver.models.cg_result import CGComparisonResult
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.shared.device import Agreed, Diverged, RepeatAgreement, SingleRun, Unchecked
from neuralls.shared.rhs_recipe import parse_recipe_key, recipe_key
from neuralls.shared.system_scaling import RhsScaling, parse_system_scaling
from neuralls.shared.types import (
    ComputeDevice,
    DatasetId,
    MatrixId,
    PreconditionerName,
    SetupEventId,
    SystemId,
)

DIVERGED_REPEAT_STATUS = "diverged"
"""The stored ``repeat_status`` of an event whose timing repeats gave different fingerprints."""

type _Schema = dict[str, pl.DataType | type[pl.DataType]]

SETUP_EVENT_SCHEMA: _Schema = {
    "setup_event_id": pl.String,
    "dataset": pl.String,
    "matrix_id": pl.Int64,
    "method": pl.String,
    "setup_s": pl.Float64,
    "samples_s": pl.List(pl.Float64),
    "setup_device": pl.String,
    "memo_warm_setup_s": pl.Float64,
    "memo_warm_samples_s": pl.List(pl.Float64),
    "peak_memory_bytes": pl.Int64,
    "memory_status": pl.String,
    "setup_status": pl.String,
    "failure_reason": pl.String,
    "repeat_status": pl.String,
    "repeat_first_fingerprint": pl.Int64,
    "repeat_other_fingerprint": pl.Int64,
}

SOLVE_ATTEMPT_SCHEMA: _Schema = {
    "setup_event_id": pl.String,
    "system_id": pl.String,
    "dataset": pl.String,
    "recipe": pl.String,
    "matrix_id": pl.Int64,
    "rhs_ordinal": pl.Int64,
    "method": pl.String,
    "solve_device": pl.String,
    "solve_s": pl.Float64,
    "samples_s": pl.List(pl.Float64),
    "peak_memory_bytes": pl.Int64,
    "memory_status": pl.String,
    "solve_status": pl.String,
    "iterations": pl.Int64,
    "final_relative_residual": pl.Float64,
    "failure_reason": pl.String,
    "residual_status": pl.String,
    "rhs_norm": pl.Float64,
    "true_residual_rel": pl.Float64,
    "reference_status": pl.String,
    "reference_true_residual_rel": pl.Float64,
    "reference_reason": pl.String,
    "repeat_status": pl.String,
    "repeat_first_iterations": pl.Int64,
    "repeat_other_iterations": pl.Int64,
}

CONVERGENCE_SCHEMA: _Schema = {
    "method": pl.String,
    "system_id": pl.String,
    "iteration": pl.Int32,
    "residual_rel": pl.Float64,
    "energy_error_rel": pl.Float64,
}

PLANNED_SYSTEM_SCHEMA: _Schema = {
    "system_id": pl.String,
    "dataset": pl.String,
    "recipe": pl.String,
    "matrix_id": pl.Int64,
    "rhs_ordinal": pl.Int64,
    "rtol": pl.Float64,
    "atol": pl.Float64,
    "max_iterations": pl.Int64,
    "stopping_criterion": pl.String,
    "m_max": pl.Int64,
    "reference_precision_margin": pl.Float64,
    "timing_repeats": pl.Int64,
    "timing_warmup": pl.Int64,
    "timing_statistic": pl.String,
    "system_scaling": pl.String,
    "rhs_scaling": pl.String,
}


type _StateColumns = Mapping[str, Mapping[str, tuple[str, ...]]]
"""The columns each state of a status column sets, by status column."""


def _repeat_states(value: str) -> Mapping[str, tuple[str, ...]]:
    return {
        "single": (),
        "unchecked": (),
        "agreed": (),
        DIVERGED_REPEAT_STATUS: (f"repeat_first_{value}", f"repeat_other_{value}"),
    }


_MEMORY_STATES = {"measured": ("peak_memory_bytes",), "unknown": ()}

_SETUP_STATES: _StateColumns = {
    "setup_status": {
        "completed": ("memo_warm_setup_s", "memo_warm_samples_s"),
        "failed": ("failure_reason",),
    },
    "memory_status": _MEMORY_STATES,
    "repeat_status": _repeat_states("fingerprint"),
}

_SOLVE_STATES: _StateColumns = {
    "solve_status": {
        "converged": ("final_relative_residual",),
        "failed": ("failure_reason",),
    },
    "memory_status": _MEMORY_STATES,
    "residual_status": {"measured": ("rhs_norm", "true_residual_rel"), "unmeasured": ()},
    "reference_status": {
        "solved": ("reference_true_residual_rel",),
        "unavailable": ("reference_reason",),
    },
    "repeat_status": _repeat_states("iterations"),
}

_BROKEN_OUTCOMES = {
    "a measured residual has a nonzero RHS norm; a zero right-hand side is stored unmeasured": (
        (pl.col("residual_status") == "measured") & (pl.col("rhs_norm") == 0)
    ),
    "a failure with an unmeasured residual (the solver raised or diverged) has 0 iterations": (
        (pl.col("solve_status") == "failed")
        & (pl.col("residual_status") == "unmeasured")
        & (pl.col("iterations") != 0)
    ),
}
"""What no solve attempt does, by the rule it breaks: a row `solve_outcome` would misread."""


def build_convergence_frame(
    method: PreconditionerName,
    diagnostics: Sequence[tuple[SystemId, CGComparisonResult]],
) -> pl.DataFrame:
    """One row per iteration of each system's relative residual history.

    The energy error is null for iterations the energy history does not cover,
    including every iteration of a system without a reference solution.
    """
    rows: list[dict[str, object]] = []
    for system_id, result in diagnostics:
        energy = result.error_history_a_rel
        for iteration, residual in enumerate(result.residual_history_rel):
            has_energy = energy is not None and iteration < len(energy)
            rows.append(
                {
                    "method": str(method),
                    "system_id": str(system_id),
                    "iteration": iteration,
                    "residual_rel": float(residual),
                    "energy_error_rel": (
                        float(energy[iteration]) if energy is not None and has_energy else None
                    ),
                }
            )
    return pl.DataFrame(rows, schema=CONVERGENCE_SCHEMA)


def build_setup_frame(events: Collection[MatrixSetupEvent]) -> pl.DataFrame:
    """Serialize setup events without weakening their domain representation."""
    rows: list[dict[str, object]] = []
    for event in events:
        peak_memory_bytes, memory_status = _memory_fields(event.peak_memory)
        setup_status, failure_reason, memo_warm_s, memo_warm_samples_s = _setup_outcome_fields(
            event.outcome
        )
        repeat_status, repeat_first, repeat_other = _repeat_fields(event.repeats)
        rows.append(
            {
                "setup_event_id": event.event_id,
                "dataset": event.dataset,
                "matrix_id": event.matrix_id,
                "method": event.method,
                "setup_s": event.setup_s,
                "samples_s": event.samples_s,
                "setup_device": event.setup_device.value,
                "memo_warm_setup_s": memo_warm_s,
                "memo_warm_samples_s": memo_warm_samples_s,
                "peak_memory_bytes": peak_memory_bytes,
                "memory_status": memory_status,
                "setup_status": setup_status,
                "failure_reason": failure_reason,
                "repeat_status": repeat_status,
                "repeat_first_fingerprint": repeat_first,
                "repeat_other_fingerprint": repeat_other,
            }
        )
    return pl.DataFrame(rows, schema=SETUP_EVENT_SCHEMA)


def build_solve_frame(attempts: Collection[SolveAttempt]) -> pl.DataFrame:
    """Serialize solve attempts without weakening their domain representation."""
    rows: list[dict[str, object]] = []
    for attempt in attempts:
        peak_memory_bytes, memory_status = _memory_fields(attempt.peak_memory)
        solve_status, iterations, final_residual, failure_reason = _solve_outcome_fields(
            attempt.outcome
        )
        rhs_norm, true_residual_rel, residual_status = _residual_fields(attempt.residual)
        reference_residual, reference_reason, reference_status = _reference_outcome_fields(
            attempt.exact_reference
        )
        repeat_status, repeat_first, repeat_other = _repeat_fields(attempt.repeats)
        rows.append(
            {
                "setup_event_id": attempt.setup_event_id,
                "system_id": attempt.system_id,
                "dataset": attempt.dataset,
                "recipe": recipe_key(attempt.recipe),
                "matrix_id": attempt.matrix_id,
                "rhs_ordinal": attempt.rhs_ordinal,
                "method": attempt.method,
                "solve_device": attempt.solve_device.value,
                "solve_s": attempt.solve_s,
                "samples_s": attempt.samples_s,
                "peak_memory_bytes": peak_memory_bytes,
                "memory_status": memory_status,
                "solve_status": solve_status,
                "iterations": iterations,
                "final_relative_residual": final_residual,
                "failure_reason": failure_reason,
                "residual_status": residual_status,
                "rhs_norm": rhs_norm,
                "true_residual_rel": true_residual_rel,
                "reference_status": reference_status,
                "reference_true_residual_rel": reference_residual,
                "reference_reason": reference_reason,
                "repeat_status": repeat_status,
                "repeat_first_iterations": repeat_first,
                "repeat_other_iterations": repeat_other,
            }
        )
    return pl.DataFrame(rows, schema=SOLVE_ATTEMPT_SCHEMA)


def decode_setup_frame(frame: pl.DataFrame) -> tuple[MatrixSetupEvent, ...]:
    """Rebuild the setup events a stored setup frame serializes.

    Raises:
        ValueError: The frame states no valid setup event in some row, or one setup twice.
    """
    _require_valid_columns(frame, SETUP_EVENT_SCHEMA, _SETUP_STATES)
    _require_unique(frame, ("setup_event_id",), "setup event ID")
    _require_unique(frame, ("dataset", "matrix_id", "method"), "setup key")
    return tuple(
        MatrixSetupEvent(
            event_id=SetupEventId(row["setup_event_id"]),
            dataset=DatasetId(row["dataset"]),
            matrix_id=MatrixId(row["matrix_id"]),
            method=PreconditionerName(row["method"]),
            setup_s=row["setup_s"],
            samples_s=tuple(row["samples_s"]),
            peak_memory=_decode_memory(row["memory_status"], row["peak_memory_bytes"]),
            setup_device=ComputeDevice(row["setup_device"]),
            outcome=(
                SetupCompleted(
                    memo_warm_s=row["memo_warm_setup_s"],
                    memo_warm_samples_s=tuple(row["memo_warm_samples_s"]),
                )
                if row["setup_status"] == "completed"
                else SetupFailed(reason=row["failure_reason"])
            ),
            repeats=_decode_repeats(
                row["repeat_status"],
                row["repeat_first_fingerprint"],
                row["repeat_other_fingerprint"],
            ),
        )
        for row in frame.iter_rows(named=True)
    )


def decode_solve_frame(frame: pl.DataFrame) -> tuple[SolveAttempt, ...]:
    """Rebuild the solve attempts a stored solve frame serializes.

    Raises:
        ValueError: The frame states no valid solve attempt in some row, or solves one system
            twice.
    """
    _require_valid_columns(frame, SOLVE_ATTEMPT_SCHEMA, _SOLVE_STATES)
    _require_unique(frame, ("system_id",), "solve system ID")
    for rule, broken in _BROKEN_OUTCOMES.items():
        for system_id in frame.filter(broken).get_column("system_id"):
            raise ValueError(f"solve {system_id!r}: {rule}")
    return tuple(
        SolveAttempt(
            setup_event_id=SetupEventId(row["setup_event_id"]),
            system_id=SystemId(row["system_id"]),
            dataset=DatasetId(row["dataset"]),
            recipe=parse_recipe_key(row["recipe"]),
            matrix_id=MatrixId(row["matrix_id"]),
            rhs_ordinal=row["rhs_ordinal"],
            method=PreconditionerName(row["method"]),
            solve_s=row["solve_s"],
            samples_s=tuple(row["samples_s"]),
            peak_memory=_decode_memory(row["memory_status"], row["peak_memory_bytes"]),
            outcome=(
                SolveConverged(
                    iterations=row["iterations"],
                    final_relative_residual=row["final_relative_residual"],
                )
                if row["solve_status"] == "converged"
                else SolveFailed(iterations=row["iterations"], reason=row["failure_reason"])
            ),
            residual=(
                MeasuredResidual(row["rhs_norm"], row["true_residual_rel"])
                if row["residual_status"] == "measured"
                else UnmeasuredResidual()
            ),
            exact_reference=(
                ExactSolutionSolved(row["reference_true_residual_rel"])
                if row["reference_status"] == "solved"
                else ExactSolutionUnavailable(row["reference_reason"])
            ),
            solve_device=ComputeDevice(row["solve_device"]),
            repeats=_decode_repeats(
                row["repeat_status"],
                row["repeat_first_iterations"],
                row["repeat_other_iterations"],
            ),
        )
        for row in frame.iter_rows(named=True)
    )


def _decode_repeats(status: str, first: int, other: int) -> RepeatAgreement:
    match status:
        case "single":
            return SingleRun()
        case "unchecked":
            return Unchecked()
        case "agreed":
            return Agreed()
        case _:
            return Diverged(first=first, other=other)


def _decode_memory(status: str, peak_memory_bytes: int) -> PeakMemory:
    return MeasuredPeakMemory(peak_memory_bytes) if status == "measured" else UnknownPeakMemory()


def build_planned_systems_frame(systems: Collection[SystemProvenance]) -> pl.DataFrame:
    """One row per planned system: identity and solver settings."""
    rows: list[dict[str, object]] = []
    for system in systems:
        solver = system.solver
        rows.append(
            {
                "system_id": system.tag.system_id,
                "dataset": system.tag.dataset,
                "recipe": recipe_key(system.tag.recipe),
                "matrix_id": system.tag.matrix_id,
                "rhs_ordinal": system.tag.rhs_ordinal,
                "rtol": solver.rtol,
                "atol": solver.atol,
                "max_iterations": solver.max_iterations,
                "stopping_criterion": solver.stopping_criterion,
                "m_max": solver.m_max,
                "reference_precision_margin": solver.reference_precision_margin,
                "timing_repeats": solver.timing_repeats,
                "timing_warmup": solver.timing_warmup,
                "timing_statistic": solver.timing_statistic,
                "system_scaling": json.dumps(
                    solver.system_scaling.model_dump(mode="json"), sort_keys=True
                ),
                "rhs_scaling": solver.rhs_scaling.value,
            }
        )
    return pl.DataFrame(rows, schema=PLANNED_SYSTEM_SCHEMA)


def decode_planned_systems_frame(frame: pl.DataFrame) -> tuple[SystemProvenance, ...]:
    """Rebuild the planned systems a stored planned-systems frame serializes.

    Raises:
        ValueError: The frame states no valid system in some row, or plans one twice.
    """
    _require_valid_columns(frame, PLANNED_SYSTEM_SCHEMA, {})
    _require_unique(frame, ("system_id",), "planned system ID")
    if (frame["rtol"] == 0).any():
        raise ValueError("rtol must be positive")
    return tuple(
        SystemProvenance(
            SystemTag(
                dataset=DatasetId(row["dataset"]),
                recipe=parse_recipe_key(row["recipe"]),
                matrix_id=MatrixId(row["matrix_id"]),
                rhs_ordinal=row["rhs_ordinal"],
                system_id=SystemId(row["system_id"]),
            ),
            SolverTimingContext(
                rtol=row["rtol"],
                atol=row["atol"],
                max_iterations=row["max_iterations"],
                stopping_criterion=row["stopping_criterion"],
                m_max=row["m_max"],
                reference_precision_margin=row["reference_precision_margin"],
                timing_repeats=row["timing_repeats"],
                timing_warmup=row["timing_warmup"],
                timing_statistic=row["timing_statistic"],
                system_scaling=parse_system_scaling(json.loads(row["system_scaling"])),
                rhs_scaling=RhsScaling(row["rhs_scaling"]),
            ),
        )
        for row in frame.iter_rows(named=True)
    )


def validate_setup_solve_frame_links(setup_frame: pl.DataFrame, solve_frame: pl.DataFrame) -> None:
    """Validate setup identity and outcome for every linked solve row.

    This is shared by in-memory reporting and platform artifact reuse so a
    schema-valid Parquet row cannot associate a solve with the wrong matrix,
    dataset, method, or an unsuccessful setup.
    """
    setups = setup_frame.to_dicts()
    by_id: dict[str, list[dict[str, object]]] = {}
    for row in setups:
        by_id.setdefault(str(row["setup_event_id"]), []).append(row)
    for row in solve_frame.to_dicts():
        event_id = str(row["setup_event_id"])
        matches = by_id.get(event_id, [])
        if not matches:
            raise ValueError(f"solve attempt references unknown setup event {event_id!r}")
        if len(matches) != 1:
            raise ValueError(f"solve attempt must reference exactly one setup event {event_id!r}")
        setup = matches[0]
        if setup["setup_status"] != "completed":
            raise ValueError(f"solve attempt references failed setup {event_id!r}")
        if any(row[field] != setup[field] for field in ("dataset", "matrix_id", "method")):
            raise ValueError(f"solve attempt/setup identity mismatch for {event_id!r}")


def validate_convergence_frame(frame: pl.DataFrame) -> None:
    """Refuse a stored convergence frame with an impossible value or a repeated iteration.

    Raises:
        ValueError: It has one.
    """
    _require_valid_columns(frame, CONVERGENCE_SCHEMA, {}, optional=frozenset({"energy_error_rel"}))
    _require_unique(frame, ("method", "system_id", "iteration"), "convergence row")


def _require_valid_columns(
    frame: pl.DataFrame,
    schema: _Schema,
    states: _StateColumns,
    *,
    optional: frozenset[str] = frozenset(),
) -> None:
    """Refuse a frame whose columns state no value a domain object could hold.

    Every column has ``schema``'s type, a column that belongs to a state is set exactly in its
    rows, every other one always unless it is ``optional``, no text is empty and every number is
    finite and non-negative.
    """
    if frame.schema != pl.Schema(schema):
        raise ValueError(f"unexpected event frame schema: {frame.schema}")
    for status, variants in states.items():
        _require_state(frame, status, variants)
        optional |= frozenset().union(*variants.values())
    for column in frame:
        if column.name not in optional and column.has_nulls():
            raise ValueError(f"{column.name!r} has a missing value")
        _require_possible_values(column)


def _require_state(
    frame: pl.DataFrame, status: str, variants: Mapping[str, tuple[str, ...]]
) -> None:
    """Refuse an unknown ``status`` and a row whose set columns are not those of its state."""
    stated = pl.col(status).is_in(list(variants)).fill_null(value=False)
    checks = [
        pl.col(column).is_not_null() == (pl.col(status) == state)
        for state, columns in variants.items()
        for column in columns
    ]
    wrong = frame.filter(~pl.all_horizontal(stated, *checks))
    if not wrong.is_empty():
        raise ValueError(f"columns disagree with {status!r}: {wrong.row(0, named=True)}")


def _require_possible_values(column: pl.Series) -> None:
    """Refuse an empty text and a number that is not finite and non-negative.

    A failure reason may be empty: an exception can carry no message.
    """
    if column.dtype == pl.String:
        if column.name != "failure_reason" and (column == "").any():
            raise ValueError(f"{column.name!r} must be a non-empty string")
        return
    numbers = column.explode() if column.dtype == pl.List else column
    if not (numbers.is_finite() & (numbers >= 0)).all():
        raise ValueError(f"{column.name!r} must be finite and non-negative")


def _require_unique(frame: pl.DataFrame, key: tuple[str, ...], name: str) -> None:
    repeated = frame.select(key).filter(pl.struct(key).is_duplicated())
    if not repeated.is_empty():
        raise ValueError(f"duplicate {name}: {repeated.row(0)}")


def _memory_fields(memory: PeakMemory) -> tuple[int | None, str]:
    match memory:
        case MeasuredPeakMemory(bytes=peak_memory_bytes):
            return peak_memory_bytes, "measured"
        case UnknownPeakMemory():
            return None, "unknown"
        case unreachable:
            assert_never(unreachable)


def _residual_fields(residual: ResidualMeasurement) -> tuple[float | None, float | None, str]:
    match residual:
        case MeasuredResidual(rhs_norm=rhs_norm, true_residual_rel=true_residual_rel):
            return rhs_norm, true_residual_rel, "measured"
        case UnmeasuredResidual():
            return None, None, "unmeasured"
        case unreachable:
            assert_never(unreachable)


def _reference_outcome_fields(
    reference: ExactReference,
) -> tuple[float | None, str | None, str]:
    match reference:
        case ExactSolutionSolved(true_residual_rel=residual):
            return residual, None, "solved"
        case ExactSolutionUnavailable(reason=reason):
            return None, reason, "unavailable"
        case unreachable:
            assert_never(unreachable)


def _repeat_fields(repeats: RepeatAgreement) -> tuple[str, int | None, int | None]:
    match repeats:
        case SingleRun():
            return "single", None, None
        case Unchecked():
            return "unchecked", None, None
        case Agreed():
            return "agreed", None, None
        case Diverged(first=first, other=other):
            return DIVERGED_REPEAT_STATUS, first, other
        case unreachable:
            assert_never(unreachable)


def _setup_outcome_fields(
    outcome: SetupOutcome,
) -> tuple[str, str | None, float | None, tuple[float, ...] | None]:
    match outcome:
        case SetupCompleted(memo_warm_s=memo_warm_s, memo_warm_samples_s=memo_warm_samples_s):
            return "completed", None, memo_warm_s, memo_warm_samples_s
        case SetupFailed(reason=reason):
            return "failed", reason, None, None
        case unreachable:
            assert_never(unreachable)


def _solve_outcome_fields(outcome: SolveOutcome) -> tuple[str, int, float | None, str | None]:
    match outcome:
        case SolveConverged(iterations=iterations, final_relative_residual=residual):
            return "converged", iterations, residual, None
        case SolveFailed(iterations=iterations, reason=reason):
            return "failed", iterations, None, reason
        case unreachable:
            assert_never(unreachable)
