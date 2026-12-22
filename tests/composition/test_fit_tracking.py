"""The tracking run a training result reports, checked against the session's store."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.common.results import TrainingResult

from neuralls.composition.assignments._training_artifacts import (
    REPORTED_RUN_ID_METRIC,
    REPORTED_TRACKING_URI_METRIC,
    TrackingStoreMismatchError,
    fit_tracking,
)
from neuralls.domain.solver.models.fit_record import FitTracking, TrackedRun, Untracked
from neuralls.platform.config.tracking_store import ServerStore, SqliteStore

TRACKING_STORE = ServerStore(url="http://tracking.test:5000")
"""The session's store; no test contacts it."""


def _reported(metrics: dict[str, object]) -> TrainingResult:
    return TrainingResult(model_state=None, metrics=metrics, artifacts={}, duration_seconds=0.0)


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (
            {
                REPORTED_TRACKING_URI_METRIC: "http://tracking.test:5000/",
                REPORTED_RUN_ID_METRIC: "r1",
            },
            TrackedRun(TRACKING_STORE.uri, "r1"),
        ),
        ({REPORTED_RUN_ID_METRIC: "r1"}, TrackedRun(TRACKING_STORE.uri, "r1")),
        ({REPORTED_TRACKING_URI_METRIC: TRACKING_STORE.uri}, Untracked()),
        ({}, Untracked()),
    ],
    ids=["session-store-run", "run-without-uri", "no-run-id", "nothing-reported"],
)
def test_a_reported_run_is_a_run_of_the_session_store(
    metrics: dict[str, object], expected: FitTracking
) -> None:
    assert fit_tracking(_reported(metrics), TRACKING_STORE) == expected


@pytest.mark.parametrize(
    "reported_uri",
    ["http://elsewhere.test:5000", SqliteStore(db=Path(__file__).parent / "mlflow.db").uri],
    ids=["another-server", "sqlite-for-a-server-session"],
)
def test_a_reported_uri_of_another_store_is_an_error_naming_both(reported_uri: str) -> None:
    with pytest.raises(TrackingStoreMismatchError) as mismatch:
        fit_tracking(
            _reported({REPORTED_TRACKING_URI_METRIC: reported_uri, REPORTED_RUN_ID_METRIC: "r1"}),
            TRACKING_STORE,
        )

    assert (mismatch.value.reported_uri, mismatch.value.session_uri) == (
        reported_uri,
        TRACKING_STORE.uri,
    )
