"""Tests for mark_run_failed's best-effort status update."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from neuralls.platform.tracking.mlflow_client import mark_run_failed


@pytest.mark.parametrize(
    "failure",
    [None, RuntimeError("tracking server unreachable")],
    ids=["terminated", "set-terminated-raises"],
)
def test_mark_run_failed_terminates_the_run_and_never_raises(
    failure: Exception | None,
) -> None:
    """mark_run_failed sets FAILED and, being called from an except block, never
    lets a tracking error mask the original exception."""
    client = MagicMock()
    client.set_terminated.side_effect = failure
    with patch(
        "neuralls.platform.tracking.mlflow_client.MlflowClient", return_value=client
    ) as mlflow_client_cls:
        mark_run_failed(run_id="run-abc", tracking_uri="sqlite:///tracking.db")

    mlflow_client_cls.assert_called_once_with(tracking_uri="sqlite:///tracking.db")
    client.set_terminated.assert_called_once_with("run-abc", status="FAILED")
