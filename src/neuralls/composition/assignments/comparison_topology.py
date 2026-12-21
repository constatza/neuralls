"""MLflow topology and failure recording shared by the compare and report workflows."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from dataclasses import dataclass

from loguru import logger

from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.tracking.mlflow import resolve_session_tracking
from neuralls.platform.tracking.store import TrackingStore
from neuralls.shared.workflow_failures import WorkflowFailureContext, WorkflowFailureSink


@dataclass(frozen=True, slots=True)
class ComparisonTopology:
    """Shared MLflow topology for comparison execution."""

    store: TrackingStore
    experiment_name: str
    model_store_tracking_uri: str

    @property
    def tracking_uri(self) -> str:
        """URI of the store the session runs are written to."""
        return self.store.uri


def resolve_comparison_topology(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
) -> ComparisonTopology:
    """Resolve the session's store (logged once) and the case config's experiment."""
    store = resolve_session_tracking(settings, output_root=settings.output_dir).store
    return ComparisonTopology(
        store=store,
        experiment_name=case_config_path.experiment_name,
        model_store_tracking_uri=store.uri,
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
