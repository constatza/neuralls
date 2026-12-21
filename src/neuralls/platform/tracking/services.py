"""MLflow-backed tracking services: the one place clients, stores and leases are built."""

from __future__ import annotations

from dataclasses import dataclass

from mlflow.tracking import MlflowClient

from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.tracking.artifact_access import MlflowArtifactLeaseManager
from neuralls.platform.tracking.comparison_runs import MethodRecordContext, MlflowComparisonRuns
from neuralls.platform.tracking.mlflow_client import MlflowClientFactory
from neuralls.platform.tracking.mlflow_store import MlflowIdentityStore
from neuralls.platform.tracking.run_writer import MlflowRunWriter


@dataclass(frozen=True, slots=True)
class MlflowTrackingServices:
    """Builds the MLflow collaborators composition needs from a tracking store.

    Attributes:
        client_factory (MlflowClientFactory): Builds every client, including the
            ones inside identity stores and lease managers; tests substitute a
            fake here so no collaborator reaches a real store.
    """

    client_factory: MlflowClientFactory = MlflowClient

    def client(self, tracking_store: TrackingStore) -> MlflowClient:
        """Return a client bound to ``tracking_store``: the one place its URI is read."""
        return self.client_factory(tracking_uri=tracking_store.uri)

    def identity_store(
        self, *, tracking_store: TrackingStore, experiment: str, require_checkpoint: bool = False
    ) -> MlflowIdentityStore:
        """Return the reuse lookup over one experiment of ``tracking_store``."""
        return MlflowIdentityStore(
            tracking_uri=tracking_store.uri,
            experiment=experiment,
            require_checkpoint=require_checkpoint,
            client_factory=self.client_factory,
        )

    def lease_manager(self, tracking_store: TrackingStore) -> MlflowArtifactLeaseManager:
        """Return a lease manager that resolves artifacts of ``tracking_store``."""
        return MlflowArtifactLeaseManager(client=self.client(tracking_store))

    def comparison_runs(
        self, tracking_store: TrackingStore, experiment_id: str, methods: MethodRecordContext
    ) -> MlflowComparisonRuns:
        """Return the session and method runs of comparisons in one experiment of the store."""
        return MlflowComparisonRuns(
            MlflowRunWriter(self.client(tracking_store)), experiment_id, methods
        )
