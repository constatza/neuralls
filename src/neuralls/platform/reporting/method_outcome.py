"""How one compare method ended, as its result directory records it in ``outcome.toml``.

The file holds exactly one table: ``[completed]``, empty, or ``[failed]``, the failure's
location (a ``shared/workflow_failures.py`` context: phase, method, matrix set and matrix) plus
the exception type and reason. A reader learns from it whether the method's other artifacts are
complete without opening them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from neuralls.shared.digest import Json
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName
from neuralls.shared.workflow_failures import (
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
)


@dataclass(frozen=True, slots=True)
class MethodCompleted:
    """The method ran to the end; its result directory holds its full artifact set."""


@dataclass(frozen=True, slots=True)
class MethodFailed:
    """The method stopped at a blocking failure.

    Attributes:
        context: Where it failed.
        exception_type: The class name of the exception that stopped it.
        reason: The exception's message.
    """

    context: ComparisonMatrixFailureContext
    exception_type: str
    reason: str


type MethodOutcome = MethodCompleted | MethodFailed


class OutcomeTable(StrEnum):
    """The table ``outcome.toml`` holds; ``methods.toml`` names a read result's outcome by it."""

    COMPLETED = "completed"
    FAILED = "failed"


_FAILED_FIELDS = frozenset({"phase", "method", "dataset", "matrix_id", "exception_type", "reason"})


def encode_outcome(outcome: MethodOutcome) -> dict[str, Json]:
    """The ``outcome.toml`` payload of ``outcome``."""
    match outcome:
        case MethodCompleted():
            return {OutcomeTable.COMPLETED.value: {}}
        case MethodFailed(
            context=ComparisonMatrixFailureContext(
                phase=phase, method=method, dataset=dataset, matrix_id=matrix_id
            ),
            exception_type=exception_type,
            reason=reason,
        ):
            return {
                OutcomeTable.FAILED.value: {
                    "phase": phase.value,
                    "method": str(method),
                    "dataset": str(dataset),
                    "matrix_id": int(matrix_id),
                    "exception_type": exception_type,
                    "reason": reason,
                }
            }
        case unreachable:
            assert_never(unreachable)


def decode_outcome(payload: Mapping[str, object]) -> MethodOutcome:
    """Rebuild an outcome from its ``outcome.toml`` payload; a malformed payload raises ``ValueError`` or ``TypeError``."""
    if set(payload) == {OutcomeTable.COMPLETED.value} and payload[OutcomeTable.COMPLETED] == {}:
        return MethodCompleted()
    if set(payload) != {OutcomeTable.FAILED.value}:
        raise ValueError(f"an outcome is one [completed] or [failed] table, got {sorted(payload)}")
    failed = _table(payload[OutcomeTable.FAILED])
    if set(failed) != _FAILED_FIELDS:
        raise ValueError(f"a [failed] outcome has the fields {sorted(_FAILED_FIELDS)}")
    return MethodFailed(
        context=ComparisonMatrixFailureContext(
            phase=ComparisonMatrixPhase(_text(failed, "phase")),
            method=PreconditionerName(_text(failed, "method")),
            dataset=DatasetId(_text(failed, "dataset")),
            matrix_id=MatrixId(_integer(failed, "matrix_id")),
        ),
        exception_type=_text(failed, "exception_type"),
        reason=_text(failed, "reason"),
    )


def _table(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError("[failed] must be a TOML table")
    return value


def _text(table: Mapping[str, object], key: str) -> str:
    value = table[key]
    if not isinstance(value, str):
        raise TypeError(f"outcome field {key} must be a string")
    return value


def _integer(table: Mapping[str, object], key: str) -> int:
    value = table[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"outcome field {key} must be an integer")
    return value
