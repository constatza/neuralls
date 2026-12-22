"""Record a blocking failure into the sink of its scope, keeping the exception."""

from __future__ import annotations

import contextlib
from collections.abc import Generator

from loguru import logger

from neuralls.shared.workflow_failures import WorkflowFailureContext, WorkflowFailureSink


@contextlib.contextmanager
def failure_boundary(
    sink: WorkflowFailureSink,
    context: WorkflowFailureContext,
    *,
    recorded_exception_ids: set[int] | None = None,
) -> Generator[None]:
    """Record a blocking failure while preserving its exact exception and traceback.

    An exception already recorded by an inner boundary sharing ``recorded_exception_ids`` is
    re-raised without being recorded again, so the narrowest scope keeps the record.
    """
    try:
        yield
    except Exception as exc:
        exc.add_note(f"Comparison workflow context: {context!r}")
        exception_id = id(exc)
        if recorded_exception_ids is not None and exception_id in recorded_exception_ids:
            raise
        if recorded_exception_ids is not None:
            recorded_exception_ids.add(exception_id)
        try:
            sink.record(context, exc)
        except Exception as diagnostic_exc:  # noqa: BLE001
            logger.warning(
                "Failure diagnostics raised while preserving '{}': {}",
                exc,
                diagnostic_exc,
            )
        raise
