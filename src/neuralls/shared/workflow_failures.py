"""Typed locations for blocking comparison-workflow failures."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName


class ComparisonMatrixPhase(StrEnum):
    """Blocking phases tied to one method/matrix pair."""

    REALIZED_FACT_CAPTURE = "realized_fact_capture"


@dataclass(frozen=True, slots=True)
class ComparisonMatrixFailureContext:
    """Location of a blocking failure of one method on one matrix."""

    phase: ComparisonMatrixPhase
    method: PreconditionerName
    dataset: DatasetId
    matrix_id: MatrixId


class WorkflowFailureSink(Protocol):
    """Records a blocking failure without owning exception transport."""

    def record(self, context: ComparisonMatrixFailureContext, exc: Exception) -> None:
        """Record the failure into the result of the method this sink is bound to."""
        ...
