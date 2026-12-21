"""MLflow topology and failure recording shared by the compare and report workflows."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from dataclasses import dataclass

from loguru import logger

from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.tracking.mlflow import resolve_session_tracking
from neuralls.shared.workflow_failures import WorkflowFailureContext, WorkflowFailureSink


@dataclass(frozen=True, slots=True)
class ComparisonTopology:
    """Shared MLflow topology for comparison execution.

    Attributes:
        store: The session's store: its runs are written there and the training runs
            the methods resolve checkpoints from are read there.
        experiment_name: The case config's experiment.
    """

    store: TrackingStore
    experiment_name: str


def resolve_comparison_topology(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
) -> ComparisonTopology:
    """Resolve the session's store (logged once) and the case config's experiment."""
    return ComparisonTopology(
        store=resolve_session_tracking(settings).store,
        experiment_name=case_config_path.experiment_name,
    )


@contextlib.contextmanager
def failure_boundary(
    sink: WorkflowFailureSink,
    context: WorkflowFailureContext,
    *,
    recorded_exception_ids: set[int] | None = None,
) -> Generator[None]:
    """Record a blocking failure while preserving its exact exception and traceback."""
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
