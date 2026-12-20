"""Tests for MLflow artifact selection policy."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fakes.mlflow_client import FakeMlflowClient

from neuralls.platform.tracking.artifact_selection import (
    SPLIT_ARTIFACT_DIR,
    has_artifact_dir,
    list_artifact_files,
)

SPLIT_FILE_A = f"{SPLIT_ARTIFACT_DIR}/a.json"
NESTED_SPLIT_FILE = f"{SPLIT_ARTIFACT_DIR}/nested/b.json"
NO_ARTIFACTS: dict[str, str] = {}


@pytest.fixture
def client(tmp_path: Path) -> FakeMlflowClient:
    return FakeMlflowClient(artifact_root=tmp_path / "artifacts")


def test_list_artifact_files_filters_directories(client: FakeMlflowClient) -> None:
    run_id = client.add_run("run", checkpoints=NO_ARTIFACTS)
    client.add_run_artifact(run_id, SPLIT_FILE_A, "{}")
    client.add_run_artifact(run_id, NESTED_SPLIT_FILE, "{}")

    result = list_artifact_files(client, run_id=run_id, artifact_dir=SPLIT_ARTIFACT_DIR)

    assert result == (SPLIT_FILE_A,)
    assert client.list_calls == [(run_id, SPLIT_ARTIFACT_DIR)]


def test_has_artifact_dir_rejects_unsafe_dir_before_listing(client: FakeMlflowClient) -> None:
    run_id = client.add_run("run", checkpoints=NO_ARTIFACTS)

    with pytest.raises(ValueError):
        has_artifact_dir(client, run_id=run_id, artifact_dir="../config")

    assert client.list_calls == []
