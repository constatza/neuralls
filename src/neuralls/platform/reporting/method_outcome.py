"""How one compare method ended: the compare reading of its result envelope's outcome.

A failure's envelope context locates it by phase, method, matrix set and matrix (a
``shared/workflow_failures.py`` context).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from neuralls.platform.reporting.result_envelope import (
    Completed,
    ContextValue,
    Failed,
    StageOutcome,
)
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


class _ContextKey(StrEnum):
    """The keys locating a compare failure in its outcome's context."""

    PHASE = "phase"
    METHOD = "method"
    DATASET = "dataset"
    MATRIX_ID = "matrix_id"


def stage_outcome_of(outcome: MethodOutcome) -> StageOutcome:
    """The outcome as the result envelope records it."""
    match outcome:
        case MethodCompleted():
            return Completed()
        case MethodFailed(
            context=ComparisonMatrixFailureContext(
                phase=phase, method=method, dataset=dataset, matrix_id=matrix_id
            ),
            exception_type=exception_type,
            reason=reason,
        ):
            return Failed(
                exception_type,
                reason,
                {
                    _ContextKey.PHASE.value: phase.value,
                    _ContextKey.METHOD.value: str(method),
                    _ContextKey.DATASET.value: str(dataset),
                    _ContextKey.MATRIX_ID.value: int(matrix_id),
                },
            )
        case unreachable:
            assert_never(unreachable)


def method_outcome_of(outcome: StageOutcome) -> MethodOutcome:
    """The method's outcome an envelope records.

    Raises:
        ValueError: A failure's context has other keys than a compare failure's, or names no
            phase.
        TypeError: The matrix id is no integer.
    """
    match outcome:
        case Completed():
            return MethodCompleted()
        case Failed(exception_type=exception_type, reason=reason, context=context):
            return MethodFailed(_failure_context(context), exception_type, reason)
        case unreachable:
            assert_never(unreachable)


def _failure_context(context: Mapping[str, ContextValue]) -> ComparisonMatrixFailureContext:
    if set(context) != set(_ContextKey):
        raise ValueError(f"a compare failure's context has the fields {sorted(_ContextKey)}")
    matrix_id = context[_ContextKey.MATRIX_ID]
    if not isinstance(matrix_id, int):
        raise TypeError(f"outcome context {_ContextKey.MATRIX_ID} must be an integer")
    return ComparisonMatrixFailureContext(
        phase=ComparisonMatrixPhase(context[_ContextKey.PHASE]),
        method=PreconditionerName(str(context[_ContextKey.METHOD])),
        dataset=DatasetId(str(context[_ContextKey.DATASET])),
        matrix_id=MatrixId(matrix_id),
    )
