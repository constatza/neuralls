from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import neuralls.platform.tracking.mlflow as tracking_mlflow
from neuralls.platform.config.resolution import MlflowPaths, build_sqlite_tracking_uri
from neuralls.platform.tracking.mlflow import (
    build_runtime_environment,
    build_workflow_environment,
    resolve_runtime_tracking_config,
    runtime_paths_from_env,
)


def test_build_workflow_environment_uses_default_output_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Patch out tracking.toml so only the sqlite fallback path is exercised.
    monkeypatch.setattr(tracking_mlflow, "load_tracking_config", lambda: None)
    runtime = build_workflow_environment(
        tracking_uri=None,
        artifact_location=None,
        default_output_root=tmp_path,
        config_dir=tmp_path,
    )

    assert runtime.tracking_uri == f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    assert runtime.artifact_uri == str((tmp_path / "mlartifacts").resolve())
    assert runtime.is_explicit is False


@pytest.mark.parametrize(
    ("case_uri", "expected_uri"),
    [
        (None, "http://tracking.test:5000"),
        ("http://case-override:5000", "http://case-override:5000"),
    ],
    ids=["tracking_toml", "case_uri_overrides"],
)
def test_build_workflow_environment_resolves_the_case_uri_over_tracking_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case_uri: str | None, expected_uri: str
) -> None:
    from neuralls.platform.config.models.experiments import SharedTrackingSettings

    shared = SharedTrackingSettings(uri="http://tracking.test:5000")
    monkeypatch.setattr(tracking_mlflow, "load_tracking_config", lambda: shared)
    runtime = build_workflow_environment(
        tracking_uri=case_uri,
        artifact_location=None,
        default_output_root=tmp_path,
        config_dir=tmp_path,
    )

    assert runtime.tracking_uri == expected_uri
    assert runtime.is_explicit is True


def test_build_workflow_environment_anchors_relative_case_sqlite_at_config_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tracking_mlflow, "load_tracking_config", lambda: None)
    case_dir = tmp_path / "case"

    runtime = build_workflow_environment(
        tracking_uri="sqlite:///out/mlruns/mlflow.db",
        artifact_location=None,
        default_output_root=tmp_path / "unused",
        config_dir=case_dir,
    )

    assert runtime.tracking_uri == build_sqlite_tracking_uri(case_dir / "out/mlruns/mlflow.db")
    assert runtime.artifact_uri == str(case_dir / "out" / "mlartifacts")


def test_build_workflow_environment_anchors_case_artifacts_at_config_dir_under_shared_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from neuralls.platform.config.models.experiments import SharedTrackingSettings

    shared = SharedTrackingSettings(uri="sqlite:///shared/mlflow.db")
    monkeypatch.setattr(tracking_mlflow, "load_tracking_config", lambda: shared)
    monkeypatch.setattr(
        tracking_mlflow, "DEFAULT_TRACKING_TOML", tmp_path / "shared-dir" / "t.toml"
    )
    case_dir = tmp_path / "case"

    runtime = build_workflow_environment(
        tracking_uri=None,
        artifact_location="arts",
        default_output_root=tmp_path / "unused",
        config_dir=case_dir,
    )

    assert runtime.tracking_uri == build_sqlite_tracking_uri(
        tmp_path / "shared-dir" / "shared" / "mlflow.db"
    )
    assert runtime.artifact_uri == str(case_dir / "arts")


def test_build_runtime_environment_rejects_relative_artifact_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.test:5000")
    monkeypatch.setenv("MLFLOW_ARTIFACT_URI", "relative/artifacts")

    with pytest.raises(ValueError, match="MLFLOW_ARTIFACT_URI"):
        build_runtime_environment(tmp_path / "unused", default_output_root=tmp_path)


def test_runtime_tracking_values_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = {
        "MLFLOW_TRACKING_URI": f"sqlite:///{(tmp_path / 'runtime.db').as_posix()}",
        "MLFLOW_ARTIFACT_URI": str(tmp_path / "runtime-artifacts"),
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert runtime_paths_from_env(env) == MlflowPaths(
        tracking_uri=env["MLFLOW_TRACKING_URI"], artifact_uri=env["MLFLOW_ARTIFACT_URI"]
    )
    assert resolve_runtime_tracking_config() == (
        env["MLFLOW_TRACKING_URI"],
        env["MLFLOW_ARTIFACT_URI"],
    )


def _tracking_only(root: Path) -> dict[str, str]:
    return {"MLFLOW_TRACKING_URI": f"sqlite:///{(root / 'existing.db').as_posix()}"}


def _tracking_and_artifacts(root: Path) -> dict[str, str]:
    return {**_tracking_only(root), "MLFLOW_ARTIFACT_URI": str(root / "existing-artifacts")}


@pytest.mark.parametrize(
    "env_of", [_tracking_only, _tracking_and_artifacts], ids=["tracking-only", "both"]
)
def test_build_runtime_environment_keeps_existing_tracking_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_of: Callable[[Path], dict[str, str]],
) -> None:
    env = env_of(tmp_path)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    runtime = build_runtime_environment(tmp_path / "unused", default_output_root=tmp_path)

    assert (runtime.env, runtime.tracking_uri, runtime.artifact_uri, runtime.is_explicit) == (
        env,
        env["MLFLOW_TRACKING_URI"],
        env.get("MLFLOW_ARTIFACT_URI"),
        True,
    )


def test_build_runtime_environment_uses_shared_tracking_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from neuralls.platform.config.models.experiments import SharedTrackingSettings

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_ARTIFACT_URI", raising=False)
    shared = SharedTrackingSettings(uri="http://tracking.test:5000")
    monkeypatch.setattr(tracking_mlflow, "load_tracking_config", lambda: shared)

    runtime = build_runtime_environment(tmp_path / "unused", default_output_root=tmp_path)

    assert runtime.tracking_uri == "http://tracking.test:5000"
    assert runtime.is_explicit is True


def test_build_runtime_environment_falls_back_to_local_sqlite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_ARTIFACT_URI", raising=False)
    monkeypatch.setattr(tracking_mlflow, "load_tracking_config", lambda: None)

    runtime = build_runtime_environment(tmp_path / "fallback", default_output_root=tmp_path)

    assert (
        runtime.tracking_uri
        == f"sqlite:///{(tmp_path / 'fallback' / 'mlruns' / 'mlflow.db').as_posix()}"
    )
    assert runtime.is_explicit is False
