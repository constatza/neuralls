"""The stored form of an offline stage: a fit in ``summary.toml``, or a cost in ``methods.toml``.

A method's fit stage is the ``[fit]`` table of its ``summary.toml``: the fit measured inside the
comparison, or a trained model's training wall time read from its fit record; a report lists each
completed method's charged generation and whole offline cost in ``methods.toml``.

A stage states its ``status`` and carries exactly the fields of that status, so a stage that
is unavailable stores no number and one that does not apply stores nothing else; a measured fit
adds its timed samples and device. Compare stores only the fit: the generation share of a
method's offline cost is charged by the report, from the dataset timings, so a new generation
timing never reruns compare. The status and fit-origin names are also the names
cost-breakdown tables use.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import assert_never

from neuralls.domain.solver.models.cost import (
    FitJob,
    FitOrigin,
    FitStage,
    InlineFit,
    Known,
    MeasuredFit,
    NoFit,
    NotApplicable,
    StageCost,
    Unavailable,
)
from neuralls.shared.types import CostProvenance, FitDevice

type StagePayload = dict[str, str | int | float | list[float]]


class StageStatus(StrEnum):
    """Which `StageCost` variant a stored stage is."""

    NOT_APPLICABLE = "not_applicable"
    KNOWN = "known"
    UNAVAILABLE = "unavailable"


def stage_status(cost: StageCost) -> StageStatus:
    """The status that names the variant of ``cost``."""
    match cost:
        case NotApplicable():
            return StageStatus.NOT_APPLICABLE
        case Known():
            return StageStatus.KNOWN
        case Unavailable():
            return StageStatus.UNAVAILABLE
        case unreachable:
            assert_never(unreachable)


class FitOriginKind(StrEnum):
    """Which `FitOrigin` variant a cost-breakdown row states."""

    NONE = "none"
    INLINE = "inline"
    JOB = "job"


def fit_origin_kind(origin: FitOrigin) -> FitOriginKind:
    """The kind that names the variant of ``origin``."""
    match origin:
        case NoFit():
            return FitOriginKind.NONE
        case InlineFit():
            return FitOriginKind.INLINE
        case FitJob():
            return FitOriginKind.JOB
        case unreachable:
            assert_never(unreachable)


def encode_fit_stage(fit: FitStage) -> StagePayload:
    """The ``[fit]`` table of ``summary.toml``.

    Raises:
        ValueError: A bare known fit is measured: a live fit keeps its samples (`MeasuredFit`).
    """
    match fit:
        case MeasuredFit(cost=cost, samples_seconds=samples, device=device):
            return {**encode_stage(cost), "samples_seconds": list(samples), "device": device.value}
        case Known(provenance=CostProvenance.MEASURED):
            raise ValueError("a measured fit is stored with its samples, never as a bare cost")
        case NotApplicable() | Known() | Unavailable():
            return encode_stage(fit)
        case unreachable:
            assert_never(unreachable)


def encode_stage(cost: StageCost) -> StagePayload:
    """A stage cost as a table that states its ``status`` and only that status's fields."""
    status = stage_status(cost)
    match cost:
        case NotApplicable():
            return {"status": status.value}
        case Known() as known:
            stage: StagePayload = {
                "status": status.value,
                "seconds": known.wall_time_seconds,
                "provenance": known.provenance.value,
            }
            if known.peak_memory_bytes is not None:
                stage["peak_bytes"] = known.peak_memory_bytes
            return stage
        case Unavailable(reason=reason):
            return {"status": status.value, "reason": reason}
        case unreachable:
            assert_never(unreachable)


def decode_fit_stage(payload: object) -> FitStage:
    """Read the ``[fit]`` table back: a measured fit states its samples and device.

    Raises:
        TypeError: The table is missing or a field has the wrong type.
        ValueError: The status or provenance is unknown, or a number is out of range.
    """
    stage = decode_stage(payload, "fit")
    match stage:
        case Known(provenance=CostProvenance.MEASURED) if isinstance(payload, dict):
            return MeasuredFit(
                stage,
                _samples(payload.get("samples_seconds")),
                FitDevice(payload.get("device")),
            )
        case NotApplicable() | Known() | Unavailable():
            return stage
        case unreachable:
            assert_never(unreachable)


def _samples(value: object) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise TypeError("offline fit samples_seconds must be a non-empty list")
    return tuple(_non_negative_seconds(sample, "fit sample") for sample in value)


def decode_stage(payload: object, name: str) -> StageCost:
    """Read a stage table back; ``name`` names the stage in errors.

    Raises:
        TypeError: The table is missing or a field has the wrong type.
        ValueError: The status is unknown, or a number is out of range.
    """
    if not isinstance(payload, dict):
        raise TypeError(f"offline {name} stage is missing")
    match StageStatus(payload.get("status")):
        case StageStatus.NOT_APPLICABLE:
            return NotApplicable()
        case StageStatus.KNOWN:
            return _decode_known(payload, "seconds", name)
        case StageStatus.UNAVAILABLE:
            return _decode_unavailable(payload, name)
        case unreachable:
            assert_never(unreachable)


def _decode_unavailable(payload: dict[str, object], name: str) -> Unavailable:
    reason = payload.get("reason")
    if not isinstance(reason, str):
        raise TypeError(f"offline {name} stage has no reason")
    return Unavailable(reason)


def _decode_known(payload: dict[str, object], seconds_key: str, name: str) -> Known:
    return Known(
        _non_negative_seconds(payload.get(seconds_key), name),
        _peak_bytes(payload.get("peak_bytes"), name),
        CostProvenance(payload.get("provenance")),
    )


def _number(value: object, what: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{what} must be a number")
    return float(value)


def _non_negative_seconds(value: object, name: str) -> float:
    value = _number(value, f"offline {name} seconds")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"offline {name} seconds must be finite and non-negative")
    return float(value)


def _peak_bytes(value: object, name: str) -> int | None:
    match value:
        case None:
            return None
        case int() if not isinstance(value, bool) and value >= 0:
            return value
        case _:
            raise ValueError(f"offline {name} peak bytes must be a non-negative integer")
