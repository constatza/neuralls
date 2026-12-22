"""Port for the tracking collaborators composition builds from a tracking store."""

from __future__ import annotations

from typing import Protocol

from mlflow.tracking import MlflowClient

from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.tracking.services import MlflowTrackingServices


class TrackingServices(Protocol):
    """Factory for the clients of one tracking store.

    Composition asks this port instead of constructing MLflow objects, so the
    entry point picks the backend once and tests substitute fakes.
    """

    def client(self, tracking_store: TrackingStore) -> MlflowClient:
        """Return a client bound to ``tracking_store``."""
        ...


# Stateless and immutable: entry points default to it so only the CLI and tests choose otherwise.
MLFLOW_TRACKING: TrackingServices = MlflowTrackingServices()
