"""MLflow client helpers: key sanitizing, experiment creation, artifact upload and run lookup."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from dlkit.infrastructure.io import url_resolver
from mlflow.tracking import MlflowClient

import neuralls.platform.tracking.mlflow as tracking_mlflow
from neuralls.platform.config.resolution import MlflowPaths
from neuralls.platform.tracking.mlflow import (
    ensure_experiment,
    quote_filter_value,
    sanitize_metric_key_segment,
)
from neuralls.platform.tracking.mlflow_client import (
    find_mlflow_run,
    log_artifacts_to_mlflow,
    log_batch_artifacts_to_mlflow,
)


@pytest.fixture
def same_named_eval_and_training_runs(mlflow_tracking_uri: str) -> str:
    """A training run, then a newer evaluation run with the same name, in `case/config`."""
    client = MlflowClient(tracking_uri=mlflow_tracking_uri)
    experiment_id = client.create_experiment("case/config")
    training = client.create_run(experiment_id, run_name="mlp", tags={"phase": "training"})
    client.create_run(experiment_id, run_name="mlp", tags={"phase": "evaluation"})
    return training.info.run_id


class DummyExperimentClient:
    """The experiment calls ``ensure_experiment`` makes on its client."""

    def __init__(self) -> None:
        self.experiments: dict[str, SimpleNamespace] = {}

    def get_experiment_by_name(self, name: str) -> SimpleNamespace | None:
        return self.experiments.get(name)

    def get_experiment(self, experiment_id: str) -> SimpleNamespace:
        return next(exp for exp in self.experiments.values() if exp.experiment_id == experiment_id)

    def create_experiment(self, name: str, artifact_location: str) -> str:
        exp_id = f"exp-{len(self.experiments)}"
        self.experiments[name] = SimpleNamespace(
            experiment_id=exp_id,
            artifact_location=artifact_location,
        )
        return exp_id


@pytest.fixture
def dummy_mlflow(monkeypatch: pytest.MonkeyPatch) -> DummyExperimentClient:
    stub = DummyExperimentClient()
    monkeypatch.setattr(tracking_mlflow, "MlflowClient", lambda tracking_uri: stub)
    return stub


def test_sanitize_metric_key_segment_replaces_invalid_characters() -> None:
    assert sanitize_metric_key_segment("Residual | Error / Foo") == "Residual_Error_Foo"
    assert sanitize_metric_key_segment("///", default="fallback") == "fallback"


def test_quote_filter_value_escapes_backslashes_and_quotes() -> None:
    assert quote_filter_value(r"foo\bar'baz") == r"foo\\bar\'baz"


def test_ensure_experiment_uses_file_uri_for_local_artifact_root(
    dummy_mlflow: DummyExperimentClient,
    tmp_path: Path,
) -> None:
    paths = MlflowPaths(
        tracking_uri=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
        artifact_uri=str(tmp_path / "mlartifacts"),
    )

    exp_id = ensure_experiment("demo-file-uri", paths)

    assert exp_id == "exp-0"
    assert dummy_mlflow.experiments["demo-file-uri"].artifact_location == (
        url_resolver.build_uri((tmp_path / "mlartifacts").resolve(), scheme="file")
    )


def test_ensure_experiment_omits_artifact_location_for_remote_tracking_when_unconfigured(
    dummy_mlflow: DummyExperimentClient,
) -> None:
    """Regression: a new experiment on remote tracking must not get a CWD-derived

    local ``file://`` artifact_location when no artifact destination was
    configured — that's what silently created hashed run-id directories in
    the project root. ``artifact_location`` must be omitted so the tracking
    server picks its own default.
    """
    paths = MlflowPaths(tracking_uri="http://localhost:5000", artifact_uri=None)

    exp_id = ensure_experiment("demo-remote", paths)

    assert exp_id == "exp-0"
    assert dummy_mlflow.experiments["demo-remote"].artifact_location is None


def test_ensure_experiment_raises_for_preexisting_local_artifact_location_under_remote_tracking(
    dummy_mlflow: DummyExperimentClient,
) -> None:
    """Regression: an experiment already poisoned with a local artifact_location

    (e.g. by the bug above, before this fix) must fail loudly on reuse rather
    than silently keep writing local files — ``artifact_location`` is
    immutable after creation, so this can't be fixed in place.
    """
    dummy_mlflow.experiments["poisoned"] = SimpleNamespace(
        experiment_id="exp-poisoned",
        artifact_location="file:///home/archer/projects/dl-experiments",
    )
    paths = MlflowPaths(tracking_uri="http://localhost:5000", artifact_uri=None)

    with pytest.raises(RuntimeError):
        ensure_experiment("poisoned", paths)


def test_log_artifacts_to_mlflow_excludes_checkpoints(tmp_path: Path) -> None:
    """Workspace upload should not re-log checkpoints already handled by DLKit."""
    workspace_root = tmp_path / "workspace"
    for name in ("checkpoints", "figures", "metrics", "predictions", "config"):
        directory = workspace_root / name
        directory.mkdir(parents=True)
        (directory / f"{name}.txt").write_text(name, encoding="utf-8")

    with patch("neuralls.platform.tracking.mlflow_client.MlflowClient") as mock_client_cls:
        client = mock_client_cls.return_value
        log_artifacts_to_mlflow(
            tracking_uri=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
            run_id="run-1",
            workspace_root=workspace_root,
        )

    logged_paths = [Path(call.args[1]).name for call in client.log_artifacts.call_args_list]
    assert set(logged_paths) == {"figures", "metrics", "predictions", "config"}


def test_log_batch_artifacts_to_mlflow_uploads_only_existing_files(tmp_path: Path) -> None:
    """No plot is produced when a metric is missing for every result — that file
    must simply be skipped, not uploaded as missing/empty.
    """
    work_root = tmp_path / "work"
    work_root.mkdir()
    (work_root / "batch_eval_labels.json").write_text("{}", encoding="utf-8")
    # "batch_metric_mae.png" intentionally not created.

    with patch("neuralls.platform.tracking.mlflow_client.MlflowClient") as mock_client_cls:
        client = mock_client_cls.return_value
        log_batch_artifacts_to_mlflow(
            tracking_uri=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
            run_id="run-1",
            work_root=work_root,
            flat_files=("batch_metric_mae.png", "batch_eval_labels.json"),
        )

    logged_paths = [Path(call.args[1]).name for call in client.log_artifact.call_args_list]
    assert logged_paths == ["batch_eval_labels.json"]


def test_find_mlflow_run_matches_only_the_training_run(
    mlflow_tracking_uri: str, same_named_eval_and_training_runs: str
) -> None:
    """The experiment is shared with evaluation runs of the same name."""
    found = find_mlflow_run(
        tracking_uri=mlflow_tracking_uri, experiment_name="case/config", run_name="mlp"
    )

    assert found is not None
    assert found[1] == same_named_eval_and_training_runs
