"""How one compare method ended, as its result directory records it in ``outcome.toml``.

The file holds exactly one table: ``[completed]``, empty, or ``[failed]``, the failure's
location (a ``shared/workflow_failures.py`` context, its ``scope`` naming which one) plus the
exception type and reason. A reader learns from it whether the method's other artifacts are
complete without opening them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import assert_never

from neuralls.shared.digest import Json
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName, SystemId
from neuralls.shared.workflow_failures import (
    ComparisonBatchFailureContext,
    ComparisonBatchPhase,
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
    ComparisonMethodFailureContext,
    ComparisonMethodPhase,
    WorkflowFailureContext,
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

    context: WorkflowFailureContext
    exception_type: str
    reason: str


type MethodOutcome = MethodCompleted | MethodFailed


class _OutcomeTable(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


class _FailureScope(StrEnum):
    BATCH = "batch"
    METHOD = "method"
    MATRIX = "matrix"


_FAILURE_FIELDS = frozenset({"scope", "phase", "exception_type", "reason"})
_SCOPE_FIELDS: Mapping[_FailureScope, frozenset[str]] = {
    _FailureScope.BATCH: frozenset({"case_config_path"}),
    _FailureScope.METHOD: frozenset({"method", "config_digest", "system_ids"}),
    _FailureScope.MATRIX: frozenset({"method", "dataset", "matrix_id"}),
}


def encode_outcome(outcome: MethodOutcome) -> dict[str, Json]:
    """The ``outcome.toml`` payload of ``outcome``."""
    match outcome:
        case MethodCompleted():
            return {_OutcomeTable.COMPLETED.value: {}}
        case MethodFailed(context=context, exception_type=exception_type, reason=reason):
            failed: dict[str, Json] = {
                **_encode_context(context),
                "exception_type": exception_type,
                "reason": reason,
            }
            return {_OutcomeTable.FAILED.value: failed}
        case unreachable:
            assert_never(unreachable)


def decode_outcome(payload: Mapping[str, object]) -> MethodOutcome:
    """Rebuild an outcome from its ``outcome.toml`` payload; a malformed payload raises ``ValueError`` or ``TypeError``."""
    if set(payload) == {_OutcomeTable.COMPLETED.value} and payload[_OutcomeTable.COMPLETED] == {}:
        return MethodCompleted()
    if set(payload) != {_OutcomeTable.FAILED.value}:
        raise ValueError(f"an outcome is one [completed] or [failed] table, got {sorted(payload)}")
    failed = _table(payload[_OutcomeTable.FAILED])
    scope = _FailureScope(_text(failed, "scope"))
    expected = _FAILURE_FIELDS | _SCOPE_FIELDS[scope]
    if set(failed) != expected:
        raise ValueError(f"a [failed] {scope} outcome has the fields {sorted(expected)}")
    return MethodFailed(
        context=_decode_context(scope, failed),
        exception_type=_text(failed, "exception_type"),
        reason=_text(failed, "reason"),
    )


def _encode_context(context: WorkflowFailureContext) -> dict[str, Json]:
    match context:
        case ComparisonBatchFailureContext(phase=phase, case_config_path=case_config_path):
            return {
                "scope": _FailureScope.BATCH.value,
                "phase": phase.value,
                "case_config_path": case_config_path.as_posix(),
            }
        case ComparisonMethodFailureContext(
            phase=phase, method=method, config_digest=config_digest, system_ids=system_ids
        ):
            return {
                "scope": _FailureScope.METHOD.value,
                "phase": phase.value,
                "method": str(method),
                "config_digest": config_digest,
                "system_ids": [str(system_id) for system_id in system_ids],
            }
        case ComparisonMatrixFailureContext(
            phase=phase, method=method, dataset=dataset, matrix_id=matrix_id
        ):
            return {
                "scope": _FailureScope.MATRIX.value,
                "phase": phase.value,
                "method": str(method),
                "dataset": str(dataset),
                "matrix_id": int(matrix_id),
            }
        case unreachable:
            assert_never(unreachable)


def _decode_context(scope: _FailureScope, failed: Mapping[str, object]) -> WorkflowFailureContext:
    match scope:
        case _FailureScope.BATCH:
            return ComparisonBatchFailureContext(
                phase=ComparisonBatchPhase(_text(failed, "phase")),
                case_config_path=Path(_text(failed, "case_config_path")),
            )
        case _FailureScope.METHOD:
            return ComparisonMethodFailureContext(
                phase=ComparisonMethodPhase(_text(failed, "phase")),
                method=PreconditionerName(_text(failed, "method")),
                config_digest=_text(failed, "config_digest"),
                system_ids=tuple(SystemId(text) for text in _texts(failed, "system_ids")),
            )
        case _FailureScope.MATRIX:
            return ComparisonMatrixFailureContext(
                phase=ComparisonMatrixPhase(_text(failed, "phase")),
                method=PreconditionerName(_text(failed, "method")),
                dataset=DatasetId(_text(failed, "dataset")),
                matrix_id=MatrixId(_integer(failed, "matrix_id")),
            )
        case unreachable:
            assert_never(unreachable)


def _table(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError("[failed] must be a TOML table")
    return value


def _text(table: Mapping[str, object], key: str) -> str:
    value = table[key]
    if not isinstance(value, str):
        raise TypeError(f"outcome field {key} must be a string")
    return value


def _texts(table: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = table[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"outcome field {key} must be a list of strings")
    return tuple(value)


def _integer(table: Mapping[str, object], key: str) -> int:
    value = table[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"outcome field {key} must be an integer")
    return value
