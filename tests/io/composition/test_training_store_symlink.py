"""A sqlite store dlkit reports after resolving symlinks is the session's own store."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.common.results import TrainingResult

from neuralls.composition.assignments._training_artifacts import (
    REPORTED_RUN_ID_METRIC,
    REPORTED_TRACKING_URI_METRIC,
    fit_tracking,
)
from neuralls.domain.solver.models.fit_record import FitTracking, TrackedRun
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


def _resolve(reported: SqliteStore, session: SqliteStore) -> FitTracking:
    return fit_tracking(
        TrainingResult(
            model_state=None,
            metrics={REPORTED_TRACKING_URI_METRIC: reported.uri, REPORTED_RUN_ID_METRIC: "r1"},
            artifacts={},
            duration_seconds=0.0,
        ),
        session,
    )


def test_a_sqlite_store_reported_through_its_resolved_path_is_the_session_store(
    real_root: Path, linked_root: Path
) -> None:
    session = SqliteStore(db=linked_root / "mlruns" / "mlflow.db")

    tracking = _resolve(SqliteStore(db=real_root / "mlruns" / "mlflow.db"), session)

    assert tracking == TrackedRun(session.uri, "r1")
