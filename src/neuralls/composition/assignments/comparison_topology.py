"""The MLflow store and experiment the report workflow reads and writes."""

from __future__ import annotations

from dataclasses import dataclass

from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.tracking.mlflow import resolve_session_tracking


@dataclass(frozen=True, slots=True)
class ComparisonTopology:
    """The MLflow topology of a case's report.

    Attributes:
        store: The store the report reads its session from and writes its runs to.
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
