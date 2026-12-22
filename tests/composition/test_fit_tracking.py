"""The tracking run a training result reports, checked against the session's store."""

from __future__ import annotations

import pytest
from dlkit.common.results import TrainingResult

from neuralls.composition.assignments._training_artifacts import (
    REPORTED_RUN_ID_METRIC,
    REPORTED_TRACKING_URI_METRIC,
    TrackingStoreMismatchError,
    fit_tracking,
)
from neuralls.domain.solver.models.fit_record import FitTracking, TrackedRun, Untracked
from neuralls.platform.config.tracking_store import ServerStore

TRACKING_STORE = ServerStore(url="http://tracking.test:5000")
"""The session's store; no test contacts it."""


def _reported(metrics: dict[str, object]) -> TrainingResult:
    return TrainingResult(model_state=None, metrics=metrics, artifacts={}, duration_seconds=0.0)


_REPORTED: tuple[tuple[dict[str, object], FitTracking], ...] = (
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
)


def test_a_reported_run_is_a_run_of_the_session_store() -> None:
    assert [fit_tracking(_reported(metrics), TRACKING_STORE) for metrics, _ in _REPORTED] == [
        expected for _, expected in _REPORTED
    ]


def test_a_reported_uri_of_another_store_is_an_error_naming_both() -> None:
    reported_uri = "http://elsewhere.test:5000"
    with pytest.raises(TrackingStoreMismatchError) as mismatch:
        fit_tracking(
            _reported({REPORTED_TRACKING_URI_METRIC: reported_uri, REPORTED_RUN_ID_METRIC: "r1"}),
            TRACKING_STORE,
        )

    assert (mismatch.value.reported_uri, mismatch.value.session_uri) == (
        reported_uri,
        TRACKING_STORE.uri,
    )
