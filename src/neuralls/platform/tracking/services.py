"""MLflow-backed tracking services: the one place clients are built."""

from __future__ import annotations

from dataclasses import dataclass

from mlflow.tracking import MlflowClient

from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.tracking.mlflow_client import MlflowClientFactory


@dataclass(frozen=True, slots=True)
class MlflowTrackingServices:
    """Builds the MLflow collaborators composition needs from a tracking store.

    Attributes:
        client_factory (MlflowClientFactory): Builds every client; tests substitute a
            fake here so no collaborator reaches a real store.
    """

    client_factory: MlflowClientFactory = MlflowClient

    def client(self, tracking_store: TrackingStore) -> MlflowClient:
        """Return a client bound to ``tracking_store``: the one place its URI is read."""
        return self.client_factory(tracking_uri=tracking_store.uri)
