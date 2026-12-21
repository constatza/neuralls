"""The tracking store: parsed once from its URI, picked by env > profile > sqlite fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.tracking.store import (
    ResolvedTracking,
    ServerStore,
    SqliteStore,
    TrackingSource,
    TrackingUriError,
    TrackingUriRejection,
    parse_tracking_store,
    resolve_tracking,
)

OUTPUT_ROOT = Path("workspace/output")
"""Only names the fallback database; nothing is opened."""

ENV_STORE = ServerStore(url="http://env.test:5000")
PROFILE_STORE = ServerStore(url="http://profile.test:5000")
FALLBACK_STORE = SqliteStore(db=OUTPUT_ROOT / "mlruns" / "mlflow.db")


@pytest.mark.parametrize(
    ("env_uri", "profile_store", "expected"),
    [
        (ENV_STORE.url, PROFILE_STORE, ResolvedTracking(ENV_STORE, TrackingSource.FROM_ENV)),
        (None, PROFILE_STORE, ResolvedTracking(PROFILE_STORE, TrackingSource.FROM_PROFILE)),
        ("  ", PROFILE_STORE, ResolvedTracking(PROFILE_STORE, TrackingSource.FROM_PROFILE)),
        (None, None, ResolvedTracking(FALLBACK_STORE, TrackingSource.FALLBACK)),
    ],
    ids=["env-beats-profile", "profile", "blank-env-defers", "sqlite-fallback"],
)
def test_resolve_tracking_prefers_env_then_profile_then_the_output_root(
    env_uri: str | None, profile_store: ServerStore | None, expected: ResolvedTracking
) -> None:
    resolved = resolve_tracking(
        env_uri=env_uri, profile_store=profile_store, output_root=OUTPUT_ROOT
    )

    assert resolved == expected


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("http://tracking.test:5000/", ServerStore(url="http://tracking.test:5000")),
        ("https://tracking.test", ServerStore(url="https://tracking.test")),
    ],
    ids=["http-trailing-slash", "https"],
)
def test_a_server_uri_parses_into_a_server_store(uri: str, expected: ServerStore) -> None:
    assert parse_tracking_store(uri) == expected


def test_a_sqlite_store_round_trips_through_its_uri(tmp_path: Path) -> None:
    store = SqliteStore(db=tmp_path / "mlruns" / "mlflow.db")

    assert parse_tracking_store(store.uri) == store


@pytest.mark.parametrize(
    ("uri", "reason"),
    [
        ("file:///srv/mlruns", TrackingUriRejection.UNSUPPORTED_SCHEME),
        ("localhost:5000", TrackingUriRejection.UNSUPPORTED_SCHEME),
        ("http://", TrackingUriRejection.MISSING_HOST),
        ("sqlite:///:memory:", TrackingUriRejection.MISSING_DATABASE_PATH),
        ("sqlite://", TrackingUriRejection.MISSING_DATABASE_PATH),
        ("sqlite:///mlruns/mlflow.db", TrackingUriRejection.RELATIVE_DATABASE_PATH),
    ],
    ids=["file", "no-scheme", "no-host", "in-memory", "no-path", "relative-path"],
)
def test_an_unusable_uri_is_rejected_with_its_reason(
    uri: str, reason: TrackingUriRejection
) -> None:
    with pytest.raises(TrackingUriError) as rejected:
        parse_tracking_store(uri)

    assert (rejected.value.uri, rejected.value.reason) == (uri, reason)
