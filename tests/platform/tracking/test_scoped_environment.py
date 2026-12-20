"""``scoped_mlflow_environment`` sets MLflow variables for a block and restores the previous ones."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from neuralls.platform.tracking.environment import scoped_mlflow_environment


def test_scoped_mlflow_environment_restores_previous_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_tracking = "https://previous.invalid/mlflow"
    new_tracking = "https://current.invalid/mlflow"
    artifact_uri = str(Path("workspace") / "mlartifacts")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", old_tracking)
    monkeypatch.delenv("MLFLOW_ARTIFACT_URI", raising=False)

    with scoped_mlflow_environment(
        {
            "MLFLOW_TRACKING_URI": new_tracking,
            "MLFLOW_ARTIFACT_URI": artifact_uri,
        }
    ):
        assert os.environ["MLFLOW_TRACKING_URI"] == new_tracking
        assert os.environ["MLFLOW_ARTIFACT_URI"] == artifact_uri

    assert os.environ["MLFLOW_TRACKING_URI"] == old_tracking
    assert "MLFLOW_ARTIFACT_URI" not in os.environ
