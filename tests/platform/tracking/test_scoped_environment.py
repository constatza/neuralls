"""``scoped_mlflow_environment`` sets MLflow variables for a block and restores the previous ones."""

from __future__ import annotations

import os

import pytest

from neuralls.platform.tracking.environment import scoped_mlflow_environment


def test_scoped_mlflow_environment_restores_previous_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_tracking = "https://previous.invalid/mlflow"
    new_tracking = "https://current.invalid/mlflow"
    timeout = "30"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", old_tracking)
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_TIMEOUT", raising=False)

    with scoped_mlflow_environment(
        {
            "MLFLOW_TRACKING_URI": new_tracking,
            "MLFLOW_HTTP_REQUEST_TIMEOUT": timeout,
        }
    ):
        assert os.environ["MLFLOW_TRACKING_URI"] == new_tracking
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == timeout

    assert os.environ["MLFLOW_TRACKING_URI"] == old_tracking
    assert "MLFLOW_HTTP_REQUEST_TIMEOUT" not in os.environ
