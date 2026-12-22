"""Lightweight MLflow artifact-location tests for training, using local SQLite tracking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from neuralls.composition.assignments._training_artifacts import (
    _log_training_evaluation,
    _normalize_training_numpy_payload,
)
from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.platform.config.tracking_store import parse_tracking_store
from neuralls.platform.reporting.training_diagnostics import compute_diagnostics
from neuralls.platform.tracking.mlflow_client import log_diagnostics_to_mlflow


def _ensure_experiment(
    *,
    client: MlflowClient,
    name: str,
    artifact_root: Path,
) -> str:
    """Create experiment if needed and return id."""
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    try:
        return client.create_experiment(
            name=name,
            artifact_location=artifact_root.resolve().as_uri(),
        )
    except MlflowException:
        existing = client.get_experiment_by_name(name)
        if existing is None:
            raise
        return existing.experiment_id


def test_training_logs_diagnostics_artifact_to_mlflow_with_sqlite(
    tmp_path: Path, mlflow_tracking_uri: str
) -> None:
    """Training diagnostics are logged under figures/ in the active MLflow run."""
    output_root = tmp_path / "output"
    tracking_uri = mlflow_tracking_uri
    artifact_root = output_root / "mlartifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = _ensure_experiment(
        client=client,
        name="training-diagnostics-sqlite",
        artifact_root=artifact_root,
    )

    predictions = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
    targets = np.array([[1.1], [1.9], [3.2]], dtype=np.float64)
    contract = default_training_dataset_contract()
    normalized_payload = _normalize_training_numpy_payload(
        {
            "predictions": {"output": predictions.flatten()},
            "targets": {"y": targets.flatten()},
        },
        contract,
    )

    run_id = client.create_run(experiment_id, run_name="diag-train").info.run_id
    client.set_terminated(run_id)

    _log_training_evaluation(
        tracking_store=parse_tracking_store(tracking_uri),
        run_id=run_id,
        numpy_payload=normalized_payload,
        metrics_dir=tmp_path / "metrics",
        contract=contract,
    )

    run_data = client.get_run(run_id).data
    assert "eval/mae" in run_data.metrics
    assert "eval/mse" in run_data.metrics
    assert "eval/rmse" in run_data.metrics


def test_log_diagnostics_to_mlflow_reopens_sqlite_run_without_active_context(
    tmp_path: Path, mlflow_tracking_uri: str
) -> None:
    """Diagnostics helper logs directly to an existing SQLite-backed run."""
    output_root = tmp_path / "output"
    tracking_uri = mlflow_tracking_uri
    artifact_root = output_root / "mlartifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = _ensure_experiment(
        client=client,
        name="training-diagnostics-direct-sqlite",
        artifact_root=artifact_root,
    )

    run_id = client.create_run(experiment_id, run_name="diag-direct").info.run_id
    client.set_terminated(run_id)

    diagnostics = compute_diagnostics(
        np.array([[1.0], [2.0]], dtype=np.float64),
        np.array([[1.1], [1.9]], dtype=np.float64),
    )

    log_diagnostics_to_mlflow(tracking_uri, run_id, diagnostics)

    run_data = client.get_run(run_id).data
    assert "eval/mae" in run_data.metrics
    assert "eval/mse" in run_data.metrics
