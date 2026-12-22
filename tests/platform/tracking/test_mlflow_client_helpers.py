"""MLflow client helpers: key sanitizing, experiment creation and artifact upload."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from dlkit.infrastructure.io import url_resolver

from neuralls.platform.config.tracking_store import ServerStore, SqliteStore
from neuralls.platform.reporting.report_metrics import sanitize_metric_key_segment
from neuralls.platform.tracking.mlflow import (
    ensure_experiment_on,
    quote_filter_value,
)
from neuralls.platform.tracking.mlflow_client import log_batch_artifacts_to_mlflow

SERVER = ServerStore(url="http://localhost:5000")


class DummyExperimentClient:
    """The experiment calls ``ensure_experiment_on`` makes on its client."""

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
def dummy_mlflow() -> DummyExperimentClient:
    return DummyExperimentClient()


def test_sanitize_metric_key_segment_replaces_invalid_characters() -> None:
    assert sanitize_metric_key_segment("Residual | Error / Foo") == "Residual_Error_Foo"
    assert sanitize_metric_key_segment("///", default="fallback") == "fallback"


def test_quote_filter_value_escapes_backslashes_and_quotes() -> None:
    assert quote_filter_value(r"foo\bar'baz") == r"foo\\bar\'baz"


EXPERIMENT = "neuralls/case/config"


@pytest.mark.parametrize(
    ("store_of", "location_of"),
    [
        (
            lambda root: SqliteStore(db=root / "mlruns" / "mlflow.db"),
            lambda root: url_resolver.build_uri(root / "mlruns" / "artifacts", scheme="file"),
        ),
        (lambda _root: SERVER, lambda _root: "mlflow-artifacts:/neuralls/case/config"),
    ],
    ids=["sqlite-beside-the-database", "server-under-the-namespace"],
)
def test_a_new_experiment_keeps_its_artifacts_where_its_store_puts_them(
    dummy_mlflow: DummyExperimentClient,
    tmp_path: Path,
    store_of: Callable[[Path], SqliteStore | ServerStore],
    location_of: Callable[[Path], str],
) -> None:
    """A sqlite experiment keeps them where dlkit's sqlite backend does; a server one under
    ``neuralls/`` of the server's proxied artifact root, never a local path."""
    exp_id = ensure_experiment_on(dummy_mlflow, EXPERIMENT, store_of(tmp_path))

    assert (exp_id, dummy_mlflow.experiments[EXPERIMENT].artifact_location) == (
        "exp-0",
        location_of(tmp_path),
    )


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
    with pytest.raises(RuntimeError):
        ensure_experiment_on(dummy_mlflow, "poisoned", SERVER)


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
