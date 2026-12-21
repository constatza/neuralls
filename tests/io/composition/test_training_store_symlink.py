"""A sqlite store dlkit reports after resolving symlinks is the session's own store."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from neuralls.composition.assignments._training_artifacts import (
    REPORTED_TRACKING_URI_METRIC,
    MlflowCoordinates,
    TrackingStoreMismatchError,
    _resolve_mlflow_run_ids,
)
from neuralls.composition.tracking.run_specs import training_run_name
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.platform.config.tracking_store import SqliteStore


@pytest.fixture
def real_root(tmp_path: Path) -> Path:
    """The output root as the filesystem stores it."""
    root = tmp_path / "real-output"
    root.mkdir()
    return root


@pytest.fixture
def linked_root(tmp_path: Path, real_root: Path) -> Path:
    """A symlink to `real_root`, the spelling the session's settings use."""
    link = tmp_path / "linked-output"
    try:
        link.symlink_to(real_root, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlinks are not available: {error}")
    return link


def _resolve(
    reported: SqliteStore, session: SqliteStore, presentation: TrainingPresentation
) -> MlflowCoordinates | None:
    return _resolve_mlflow_run_ids(
        tracking=MagicMock(),
        training_result=SimpleNamespace(
            metrics={
                REPORTED_TRACKING_URI_METRIC: reported.uri,
                "mlflow_experiment_id": "e1",
                "mlflow_run_id": "r1",
            }
        ),
        tracking_store=session,
        experiment_name="Training",
        run=training_run_name(presentation, include_timestamp=False),
    )


def test_a_sqlite_store_reported_through_its_resolved_path_is_the_session_store(
    real_root: Path, linked_root: Path, training_presentation: TrainingPresentation
) -> None:
    session = SqliteStore(db=linked_root / "mlruns" / "mlflow.db")

    coordinates = _resolve(
        SqliteStore(db=real_root / "mlruns" / "mlflow.db"), session, training_presentation
    )

    assert coordinates == MlflowCoordinates(session, "e1", "r1")


def test_another_sqlite_database_under_the_same_root_is_a_mismatch(
    real_root: Path, linked_root: Path, training_presentation: TrainingPresentation
) -> None:
    session = SqliteStore(db=linked_root / "mlruns" / "mlflow.db")
    reported = SqliteStore(db=real_root / "mlruns" / "other.db")

    with pytest.raises(TrackingStoreMismatchError) as mismatch:
        _resolve(reported, session, training_presentation)

    assert (mismatch.value.reported_uri, mismatch.value.session_uri) == (
        reported.uri,
        session.uri,
    )
