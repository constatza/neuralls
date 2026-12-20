"""Unit tests for MLflow hard-cut validation and runtime helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from neuralls.platform.config.model_mlflow import normalize_model_mlflow
from neuralls.platform.config.resolution import (
    build_mlflow_environment,
    build_sqlite_tracking_uri,
    derive_output_root_from_tracking_uri,
    derive_sqlite_artifacts_destination,
    normalize_artifacts_destination,
    normalize_tracking_uri,
)
from tests.path_assertions import assert_local_path_eq


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """An absolute base directory, so anchored results do not depend on the cwd."""
    return tmp_path / "workspace"


def test_normalize_model_mlflow_rejects_tracking_uri_in_model_config(workspace: Path) -> None:
    config_path = workspace / "model.toml"
    raw = {
        "MLFLOW": {
            "enabled": True,
            "tracking_uri": build_sqlite_tracking_uri(workspace / "mlruns" / "mlflow.db"),
        }
    }

    with pytest.raises(ValueError):
        normalize_model_mlflow(raw, config_path)


def test_normalize_model_mlflow_rejects_artifacts_destination_in_model_config(
    workspace: Path,
) -> None:
    config_path = workspace / "model.toml"
    raw = {"MLFLOW": {"enabled": True, "artifacts_destination": "mlartifacts"}}

    with pytest.raises(ValueError):
        normalize_model_mlflow(raw, config_path)


def test_normalize_tracking_uri_resolves_relative_sqlite_path(workspace: Path) -> None:
    config_path = workspace / "configs" / "model.toml"

    normalized = normalize_tracking_uri(
        "sqlite:///../output/mlruns/mlflow.db",
        base_dir=config_path.parent,
    )

    expected_db = (config_path.parent / "output/mlruns/mlflow.db").resolve()
    assert normalized == build_sqlite_tracking_uri(expected_db)


def test_normalize_tracking_uri_rejects_invalid_scheme(workspace: Path) -> None:
    with pytest.raises(ValueError):
        normalize_tracking_uri("file:///tests/fixtures/mlflow.db", base_dir=workspace)


def test_normalize_artifacts_destination_resolves_relative_path(workspace: Path) -> None:
    config_path = workspace / "configs" / "experiments.toml"

    normalized = normalize_artifacts_destination(
        "../output/mlartifacts",
        base_dir=config_path.parent,
    )

    expected = (config_path.parent / "../output/mlartifacts").resolve()
    assert normalized == str(expected)


def test_build_mlflow_environment_derives_sqlite_artifact_uri(workspace: Path) -> None:
    tracking_uri = build_sqlite_tracking_uri(workspace / "mlruns" / "mlflow.db")

    env = build_mlflow_environment(tracking_uri=tracking_uri, base_dir=workspace)

    assert env["MLFLOW_TRACKING_URI"] == tracking_uri
    assert_local_path_eq(env["MLFLOW_ARTIFACT_URI"], (workspace / "mlartifacts").resolve())
    assert env["MLFLOW_ARTIFACT_URI"] == derive_sqlite_artifacts_destination(
        tracking_uri, base_dir=workspace
    )


def test_build_mlflow_environment_keeps_remote_tracking_without_artifact_uri(
    workspace: Path,
) -> None:
    tracking_uri = "https://tests.invalid/mlflow"
    env = build_mlflow_environment(tracking_uri=tracking_uri, base_dir=workspace)

    assert env == {"MLFLOW_TRACKING_URI": tracking_uri}


def test_derive_output_root_from_tracking_uri_uses_repo_output_root(workspace: Path) -> None:
    tracking_uri = build_sqlite_tracking_uri(workspace / "output" / "mlruns" / "mlflow.db")

    output_root = derive_output_root_from_tracking_uri(tracking_uri, base_dir=workspace)

    assert output_root == (workspace / "output").resolve()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-shaped path test")
def test_normalize_tracking_uri_accepts_windows_drive_letter_path(workspace: Path) -> None:
    config_path = workspace / "configs" / "experiments.toml"

    normalized = normalize_tracking_uri(
        "sqlite:///C:/neuralls/output/mlruns/mlflow.db",
        base_dir=config_path.parent,
    )

    assert normalized == "sqlite:///C:/neuralls/output/mlruns/mlflow.db"
