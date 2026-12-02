"""Normalized Polars serialization of canonical benchmark events."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import assert_never

import polars as pl

from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceSelection,
    ReferenceUnavailable,
)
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

SETUP_EVENT_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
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

SOLVE_ATTEMPT_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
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

CONVERGENCE_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "method": pl.String,
    "system_id": pl.String,
    "iteration": pl.Int32,
    "residual_rel": pl.Float64,
    "energy_error_rel": pl.Float64,
}

PLANNED_SYSTEM_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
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
    "reference_kind": pl.String,
    "reference_method": pl.String,
    "reference_reason": pl.String,
}

_REFERENCE_CONFIGURED = "configured"
_REFERENCE_NONE = "none"
_REFERENCE_UNAVAILABLE = "unavailable"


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
    """Rebuild the setup events a validated setup frame serializes."""
    validate_decoded_setup_frame(frame)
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
                else SetupFailed(reason=row["failure_reason"] or "")
            ),
            repeats=_decode_repeats(row, _SETUP_REPEAT_COLUMNS),
        )
        for row in frame.iter_rows(named=True)
    )


def decode_solve_frame(frame: pl.DataFrame) -> tuple[SolveAttempt, ...]:
    """Rebuild the solve attempts a validated solve frame serializes."""
    validate_decoded_solve_frame(frame)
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
                else SolveFailed(iterations=row["iterations"], reason=row["failure_reason"] or "")
            ),
            residual=_decode_residual(row),
            exact_reference=_decode_reference_outcome(row),
            solve_device=ComputeDevice(row["solve_device"]),
            repeats=_decode_repeats(row, _SOLVE_REPEAT_COLUMNS),
        )
        for row in frame.iter_rows(named=True)
    )


def _decode_residual(row: dict[str, object]) -> ResidualMeasurement:
    match row["residual_status"]:
        case "measured":
            return MeasuredResidual(
                rhs_norm=_finite_number(row["rhs_norm"], "RHS norm"),
                true_residual_rel=_finite_number(row["true_residual_rel"], "true residual"),
            )
        case _:
            return UnmeasuredResidual()


@dataclass(frozen=True, slots=True)
class _RepeatColumns:
    """The columns holding what a diverged repeat disagreed on, and what that value is."""

    first: str
    other: str
    value: str


_SOLVE_REPEAT_COLUMNS = _RepeatColumns(
    "repeat_first_iterations", "repeat_other_iterations", "iterations"
)
_SETUP_REPEAT_COLUMNS = _RepeatColumns(
    "repeat_first_fingerprint", "repeat_other_fingerprint", "fingerprint"
)


def _decode_repeats(row: dict[str, object], columns: _RepeatColumns) -> RepeatAgreement:
    match row["repeat_status"]:
        case "single":
            return SingleRun()
        case "unchecked":
            return Unchecked()
        case "agreed":
            return Agreed()
        case _:
            return Diverged(
                first=_required_int(row[columns.first], f"first repeat {columns.value}"),
                other=_required_int(row[columns.other], f"divergent repeat {columns.value}"),
            )


def _decode_reference_outcome(row: dict[str, object]) -> ExactReference:
    match row["reference_status"]:
        case "solved":
            return ExactSolutionSolved(
                _finite_number(row["reference_true_residual_rel"], "reference true residual")
            )
        case _:
            return ExactSolutionUnavailable(_required_text(row["reference_reason"], "reason"))


def _decode_memory(status: str, peak_memory_bytes: int | None) -> PeakMemory:
    match status:
        case "measured":
            return MeasuredPeakMemory(_required_int(peak_memory_bytes, "peak memory bytes"))
        case _:
            return UnknownPeakMemory()


def build_planned_systems_frame(systems: Collection[SystemProvenance]) -> pl.DataFrame:
    """One row per planned system: identity, solver settings, and reference state."""
    rows: list[dict[str, object]] = []
    for system in systems:
        reference_kind, reference_method, reference_reason = _reference_fields(system.reference)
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
                "reference_kind": reference_kind,
                "reference_method": reference_method,
                "reference_reason": reference_reason,
            }
        )
    return pl.DataFrame(rows, schema=PLANNED_SYSTEM_SCHEMA)


def decode_planned_systems_frame(frame: pl.DataFrame) -> tuple[SystemProvenance, ...]:
    """Validate a decoded planned-systems frame and rebuild its typed rows.

    This is the only place the flat reference columns become a ``ReferenceSelection``.
    """
    systems: list[SystemProvenance] = []
    seen: set[str] = set()
    for row in frame.to_dicts():
        system_id = _required_text(row["system_id"], "system ID")
        if system_id in seen:
            raise ValueError(f"duplicate planned system ID: {system_id!r}")
        seen.add(system_id)
        tag = SystemTag(
            dataset=DatasetId(_required_text(row["dataset"], "dataset")),
            recipe=parse_recipe_key(_required_text(row["recipe"], "recipe")),
            matrix_id=MatrixId(_required_int(row["matrix_id"], "matrix ID")),
            rhs_ordinal=_required_int(row["rhs_ordinal"], "RHS ordinal"),
            system_id=SystemId(system_id),
        )
        solver = SolverTimingContext(
            rtol=_finite_positive(row["rtol"], "rtol"),
            atol=_finite_non_negative_float(row["atol"], "atol"),
            max_iterations=_required_int(row["max_iterations"], "max iterations"),
            stopping_criterion=_required_text(row["stopping_criterion"], "stopping criterion"),
            m_max=_required_int(row["m_max"], "m_max"),
            reference_precision_margin=_finite_non_negative_float(
                row["reference_precision_margin"], "reference precision margin"
            ),
            timing_repeats=_required_int(row["timing_repeats"], "timing repeats"),
            timing_warmup=_required_int(row["timing_warmup"], "timing warmup"),
            timing_statistic=_required_text(row["timing_statistic"], "timing statistic"),
            system_scaling=parse_system_scaling(
                json.loads(_required_text(row["system_scaling"], "system scaling"))
            ),
            rhs_scaling=RhsScaling(_required_text(row["rhs_scaling"], "RHS scaling")),
        )
        systems.append(SystemProvenance(tag, solver, _decode_reference(row)))
    return tuple(systems)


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


def validate_decoded_setup_frame(frame: pl.DataFrame) -> None:
    """Reapply setup-event invariants after an untrusted frame is decoded."""
    setup_keys: set[tuple[str, int, str]] = set()
    for row in frame.to_dicts():
        event_id = _required_text(row["setup_event_id"], "setup event ID")
        dataset = _required_text(row["dataset"], "dataset")
        method = _required_text(row["method"], "method")
        matrix_id = _required_int(row["matrix_id"], "matrix ID")
        _finite_non_negative(row["setup_s"], "setup time")
        _validate_samples(row["samples_s"])
        _validate_memory(row["peak_memory_bytes"], row["memory_status"])
        status = _required_text(row["setup_status"], "setup status")
        reason = row["failure_reason"]
        if status not in {"completed", "failed"}:
            raise ValueError(f"unknown setup status: {status!r}")
        if status == "failed" and not isinstance(reason, str):
            raise ValueError(f"failed setup {event_id!r} is missing a failure reason")
        if status == "completed" and reason is not None:
            raise ValueError(f"completed setup {event_id!r} has a failure reason")
        warm = (row["memo_warm_setup_s"], row["memo_warm_samples_s"])
        if status == "completed":
            _finite_non_negative(warm[0], "memo-warm setup time")
            _validate_samples(warm[1])
            if not warm[1]:
                raise ValueError(f"completed setup {event_id!r} has no memo-warm samples")
        elif warm != (None, None):
            raise ValueError(f"failed setup {event_id!r} has memo-warm timings")
        _validate_repeat_columns(row, event_id, _SETUP_REPEAT_COLUMNS)
        key = (dataset, matrix_id, method)
        if key in setup_keys:
            raise ValueError("duplicate setup key for dataset, matrix, and method")
        setup_keys.add(key)


def validate_decoded_solve_frame(frame: pl.DataFrame) -> None:
    """Reapply solve-attempt invariants after an untrusted frame is decoded."""
    seen_systems: set[str] = set()
    for row in frame.to_dicts():
        _required_text(row["setup_event_id"], "setup event ID")
        system_id = _required_text(row["system_id"], "system ID")
        _required_text(row["dataset"], "dataset")
        parse_recipe_key(_required_text(row["recipe"], "recipe"))
        _required_int(row["matrix_id"], "matrix ID")
        _required_int(row["rhs_ordinal"], "RHS ordinal")
        _required_text(row["method"], "method")
        _finite_non_negative(row["solve_s"], "solve time")
        _validate_samples(row["samples_s"])
        _validate_memory(row["peak_memory_bytes"], row["memory_status"])
        status = _required_text(row["solve_status"], "solve status")
        _required_int(row["iterations"], "iterations")
        residual = row["final_relative_residual"]
        reason = row["failure_reason"]
        if status not in {"converged", "failed"}:
            raise ValueError(f"unknown solve status: {status!r}")
        if status == "converged":
            if residual is None:
                raise ValueError(f"converged solve {system_id!r} is missing a residual")
            _finite_non_negative(residual, "final relative residual")
            if reason is not None:
                raise ValueError(f"converged solve {system_id!r} has a failure reason")
        else:
            if residual is not None:
                raise ValueError(f"failed solve {system_id!r} has a final relative residual")
            if not isinstance(reason, str):
                raise ValueError(f"failed solve {system_id!r} is missing a failure reason")
        _validate_residual_columns(row, system_id)
        _validate_outcome_columns(row, system_id)
        _validate_repeat_columns(row, system_id, _SOLVE_REPEAT_COLUMNS)
        if system_id in seen_systems:
            raise ValueError(f"duplicate solve system ID: {system_id!r}")
        seen_systems.add(system_id)


def _validate_residual_columns(row: dict[str, object], system_id: str) -> None:
    """Payload columns of the extra residual measurements must agree with their status."""
    match row["residual_status"]:
        case "measured":
            _finite_non_negative_float(row["rhs_norm"], "RHS norm")
            _finite_non_negative_float(row["true_residual_rel"], "true relative residual")
        case "unmeasured":
            if row["rhs_norm"] is not None or row["true_residual_rel"] is not None:
                raise ValueError(f"unmeasured residual of {system_id!r} carries a value")
        case other:
            raise ValueError(f"unknown residual status: {other!r}")
    reason = row["reference_reason"]
    match row["reference_status"]:
        case "solved":
            _finite_non_negative_float(row["reference_true_residual_rel"], "reference residual")
            if reason is not None:
                raise ValueError(f"solved reference of {system_id!r} has a reason")
        case "unavailable":
            if row["reference_true_residual_rel"] is not None:
                raise ValueError(f"unavailable reference of {system_id!r} carries a residual")
            if not isinstance(reason, str) or not reason:
                raise ValueError(f"unavailable reference of {system_id!r} is missing a reason")
        case other:
            raise ValueError(f"unknown reference status: {other!r}")


def _validate_outcome_columns(row: dict[str, object], system_id: str) -> None:
    """Status columns must agree with the facts ``solve_outcome`` reads from them.

    A failed solve with an unmeasured residual is a solver that raised or returned a non-finite
    iterate, which stores no iteration count (0). A measured residual needs a nonzero
    right-hand side: a zero one has no relative residual and is stored unmeasured.
    """
    rhs_norm = row["rhs_norm"]
    if row["residual_status"] == "measured" and rhs_norm == 0.0:
        raise ValueError(
            f"measured residual of {system_id!r} has a zero RHS norm; "
            "a zero right-hand side is stored unmeasured"
        )
    if (
        row["solve_status"] == "failed"
        and row["residual_status"] == "unmeasured"
        and row["iterations"] != 0
    ):
        raise ValueError(
            f"failed solve {system_id!r} with an unmeasured residual "
            "(the solver raised or diverged) must have 0 iterations"
        )


def _validate_repeat_columns(row: dict[str, object], subject: str, columns: _RepeatColumns) -> None:
    """The divergence columns of the repeat agreement exist exactly when the repeats diverged."""
    carries_values = row[columns.first] is not None or row[columns.other] is not None
    match row["repeat_status"]:
        case "single" | "unchecked" | "agreed":
            if carries_values:
                raise ValueError(f"non-diverged repeats of {subject!r} carry a {columns.value}")
        case "diverged":
            first = _required_int(row[columns.first], f"first repeat {columns.value}")
            other = _required_int(row[columns.other], f"divergent repeat {columns.value}")
            if first == other:
                raise ValueError(f"diverged repeats of {subject!r} have an equal {columns.value}")
        case other_status:
            raise ValueError(f"unknown repeat status: {other_status!r}")


def validate_decoded_convergence_frame(frame: pl.DataFrame) -> None:
    """Reapply convergence-row invariants after an untrusted frame is decoded."""
    seen: set[tuple[str, str, int]] = set()
    for row in frame.to_dicts():
        key = (
            _required_text(row["method"], "method"),
            _required_text(row["system_id"], "system ID"),
            _required_int(row["iteration"], "iteration"),
        )
        _finite_non_negative(row["residual_rel"], "relative residual")
        if row["energy_error_rel"] is not None:
            _finite_non_negative(row["energy_error_rel"], "relative energy error")
        if key in seen:
            raise ValueError(f"duplicate convergence row: {key!r}")
        seen.add(key)


def _decode_reference(row: dict[str, object]) -> ReferenceSelection:
    kind = _required_text(row["reference_kind"], "reference kind")
    method = row["reference_method"]
    reason = row["reference_reason"]
    match kind:
        case "none":
            if method is not None or reason is not None:
                raise ValueError("a system without a reference must not name a method or reason")
            return NoReferenceConfigured()
        case "configured":
            if reason is not None:
                raise ValueError("a configured reference must not carry a reason")
            return ConfiguredReference(
                PreconditionerName(_required_text(method, "reference method"))
            )
        case "unavailable":
            return ReferenceUnavailable(
                PreconditionerName(_required_text(method, "reference method")),
                _required_text(reason, "reference reason"),
            )
        case other:
            raise ValueError(f"unknown reference kind: {other!r}")


def _reference_fields(reference: ReferenceSelection) -> tuple[str, str | None, str | None]:
    match reference:
        case NoReferenceConfigured():
            return _REFERENCE_NONE, None, None
        case ConfiguredReference(name=name):
            return _REFERENCE_CONFIGURED, name, None
        case ReferenceUnavailable(name=name, reason=reason):
            return _REFERENCE_UNAVAILABLE, name, reason
        case unreachable:
            assert_never(unreachable)


def _finite_number(value: object, name: str) -> float:
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _finite_positive(value: object, name: str) -> float:
    number = _finite_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _finite_non_negative_float(value: object, name: str) -> float:
    number = _finite_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _required_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_non_negative(value: object, name: str) -> None:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        raise TypeError(f"{name} must be finite and non-negative")
    if not isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_samples(value: object) -> None:
    if not isinstance(value, list):
        raise TypeError("timing samples must be a list")
    for sample in value:
        _finite_non_negative(sample, "timing sample")


def _validate_memory(value: object, status: object) -> None:
    if status == "unknown":
        if value is not None:
            raise ValueError("unknown memory must not carry peak bytes")
    elif status == "measured":
        _required_int(value, "peak memory bytes")
    else:
        raise ValueError(f"unknown memory status: {status!r}")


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
