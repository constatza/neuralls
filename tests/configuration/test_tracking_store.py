"""The tracking store: parsed once from its URI, picked by env > profile > sqlite fallback."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from neuralls.platform.config.tracking_store import (
    ResolvedTracking,
    ServerStore,
    SqliteStore,
    TrackingSource,
    TrackingStore,
    TrackingUri,
    TrackingUriError,
    TrackingUriRejection,
    parse_tracking_store,
    resolve_tracking,
)

OUTPUT_ROOT = Path(__file__).parent / "output"
"""An absolute output root on every OS; no test reads or writes it."""
ENV_STORE = ServerStore(url="http://env.test:5000")
PROFILE_STORE = ServerStore(url="http://profile.test:5000")


@pytest.mark.parametrize(
    ("env_uri", "profile_store", "expected"),
    [
        (ENV_STORE.url, PROFILE_STORE, ResolvedTracking(ENV_STORE, TrackingSource.FROM_ENV)),
        (None, PROFILE_STORE, ResolvedTracking(PROFILE_STORE, TrackingSource.FROM_PROFILE)),
        ("  ", PROFILE_STORE, ResolvedTracking(PROFILE_STORE, TrackingSource.FROM_PROFILE)),
    ],
    ids=["env-beats-profile", "profile", "blank-env-defers"],
)
def test_resolve_tracking_prefers_env_then_profile(
    env_uri: str | None,
    profile_store: ServerStore | None,
    expected: ResolvedTracking,
) -> None:
    resolved = resolve_tracking(
        env_uri=env_uri, profile_store=profile_store, output_root=OUTPUT_ROOT
    )

    assert resolved == expected


def test_with_no_env_or_profile_store_the_session_falls_back_to_the_output_root() -> None:
    resolved = resolve_tracking(env_uri=None, profile_store=None, output_root=OUTPUT_ROOT)

    assert resolved == ResolvedTracking(
        SqliteStore(db=OUTPUT_ROOT / "mlruns" / "mlflow.db"), TrackingSource.FALLBACK
    )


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


def test_a_sqlite_store_round_trips_through_its_uri() -> None:
    store = SqliteStore(db=OUTPUT_ROOT / "mlruns" / "mlflow.db")

    assert parse_tracking_store(store.uri) == store


@pytest.mark.parametrize(
    ("uri", "reason"),
    [
        ("file:///srv/mlruns", TrackingUriRejection.UNSUPPORTED_SCHEME),
        ("localhost:5000", TrackingUriRejection.UNSUPPORTED_SCHEME),
        ("http://", TrackingUriRejection.MISSING_HOST),
        ("sqlite:///:memory:", TrackingUriRejection.IN_MEMORY_DATABASE),
        ("sqlite://", TrackingUriRejection.MISSING_DATABASE_PATH),
        ("sqlite:///mlruns/mlflow.db", TrackingUriRejection.RELATIVE_DATABASE_PATH),
        ("sqlite:///.", TrackingUriRejection.RELATIVE_DATABASE_PATH),
        ("sqlite:////", TrackingUriRejection.ROOT_DATABASE_PATH),
        ("sqlite:////..", TrackingUriRejection.PARENT_SEGMENT),
        ("sqlite:////srv/mlflow.db?mode=ro", TrackingUriRejection.SQLITE_QUERY),
    ],
    ids=[
        "file",
        "no-scheme",
        "no-host",
        "in-memory",
        "no-path",
        "relative-path",
        "current-directory",
        "root-path",
        "parent-of-root",
        "query",
    ],
)
def test_an_unusable_uri_is_rejected_with_its_reason(
    uri: str, reason: TrackingUriRejection
) -> None:
    with pytest.raises(TrackingUriError) as rejected:
        parse_tracking_store(uri)

    assert (rejected.value.uri, rejected.value.reason) == (uri, reason)


@pytest.mark.parametrize(
    ("build", "uri", "reason"),
    [
        (
            lambda: ServerStore(url="http://tracking.test/"),
            "http://tracking.test/",
            TrackingUriRejection.TRAILING_SLASH,
        ),
        (
            lambda: ServerStore(url="ftp://host"),
            "ftp://host",
            TrackingUriRejection.UNSUPPORTED_SCHEME,
        ),
        (lambda: ServerStore(url="http://"), "http://", TrackingUriRejection.MISSING_HOST),
        (
            lambda: ServerStore(url=" http://tracking.test "),
            " http://tracking.test ",
            TrackingUriRejection.SURROUNDING_WHITESPACE,
        ),
        (
            lambda: SqliteStore(db=Path(":memory:")),
            "sqlite:///:memory:",
            TrackingUriRejection.IN_MEMORY_DATABASE,
        ),
        (
            lambda: SqliteStore(db=Path("mlruns/mlflow.db")),
            "sqlite:///mlruns/mlflow.db",
            TrackingUriRejection.RELATIVE_DATABASE_PATH,
        ),
    ],
    ids=["trailing-slash", "server-scheme", "no-host", "padded-url", "in-memory", "relative-path"],
)
def test_a_store_built_in_memory_keeps_the_same_rules(
    build: Callable[[], TrackingStore], uri: str, reason: TrackingUriRejection
) -> None:
    with pytest.raises(TrackingUriError) as rejected:
        build()

    assert (rejected.value.uri, rejected.value.reason) == (uri, reason)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only path semantics")
def test_a_windows_extended_length_database_path_is_not_a_query() -> None:
    db = Path(r"\\?\C:\mlruns\mlflow.db")

    assert SqliteStore(db=db).db == db


class _StoreHolder(BaseModel):
    store: TrackingUri


@pytest.mark.parametrize(
    "raw", [{"db": "rel.db"}, {"url": "ftp://nohost"}], ids=["sqlite-table", "server-table"]
)
def test_a_config_store_is_only_ever_its_uri_text(raw: dict[str, str]) -> None:
    """A table is not built field by field, which would skip the URI's parse."""
    with pytest.raises(ValidationError) as rejected:
        _StoreHolder.model_validate({"store": raw})

    assert [(error["loc"], error["type"]) for error in rejected.value.errors()] == [
        (("store",), "value_error")
    ]
