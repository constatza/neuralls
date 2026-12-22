"""MLflow client utilities: the client factory and batch artifact uploads.

Pure side-effecting helpers that wrap ``MlflowClient`` calls, so the workflows calling them
stay free of low-level MLflow plumbing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from mlflow.tracking import MlflowClient

# Called as ``factory(tracking_uri=...)``; tests substitute a fake client here.
type MlflowClientFactory = Callable[..., MlflowClient]


def log_batch_artifacts_to_mlflow(
    tracking_uri: str,
    run_id: str,
    work_root: Path,
    flat_files: Sequence[str],
) -> None:
    """Upload batch summary artifacts (barplot + label map) to an existing MLflow run.

    Args:
        tracking_uri: MLflow tracking URI.
        run_id: Existing MLflow run to upload into (the batch's session parent run).
        work_root: Local scratch directory the summary artifacts were staged into.
        flat_files: Individual file names under ``work_root`` to upload, when present.
    """
    client = MlflowClient(tracking_uri=tracking_uri)
    for name in flat_files:
        path = work_root / name
        if path.exists():
            client.log_artifact(run_id, str(path))
