"""The tracking store: parsed once from its URI, picked by env > profile > sqlite fallback."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.platform.config.tracking_store import (
    ResolvedTracking,
    ServerStore,
    SqliteStore,
    TrackingSource,
    TrackingStore,
    TrackingUriError,
    TrackingUriRejection,
    parse_tracking_store,
    resolve_tracking,
)

OUTPUT_ROOT = Path(__file__).parent / "output"
"""An absolute output root on every OS; no test reads or writes it."""
FILESYSTEM_ROOT = Path(OUTPUT_ROOT.anchor)
"""The root an absolute path starts from here: ``/``, or a drive such as ``D:/`` on Windows."""
ENV_STORE = ServerStore(url="http://env.test:5000")
PROFILE_STORE = ServerStore(url="http://profile.test:5000")


def test_resolve_tracking_prefers_env_then_profile_then_the_output_root() -> None:
    cases = [
        (ENV_STORE.url, PROFILE_STORE),
        (None, PROFILE_STORE),
        ("  ", PROFILE_STORE),
        (None, None),
    ]

    assert [
        resolve_tracking(env_uri=env_uri, profile_store=profile_store, output_root=OUTPUT_ROOT)
        for env_uri, profile_store in cases
    ] == [
        ResolvedTracking(ENV_STORE, TrackingSource.FROM_ENV),
        ResolvedTracking(PROFILE_STORE, TrackingSource.FROM_PROFILE),
        ResolvedTracking(PROFILE_STORE, TrackingSource.FROM_PROFILE),
        ResolvedTracking(
            SqliteStore(db=OUTPUT_ROOT / "mlruns" / "mlflow.db"), TrackingSource.FALLBACK
        ),
    ]


def test_a_store_round_trips_through_its_uri() -> None:
    sqlite = SqliteStore(db=OUTPUT_ROOT / "mlruns" / "mlflow.db")

    assert [parse_tracking_store(uri) for uri in ("http://tracking.test:5000/", sqlite.uri)] == [
        ServerStore(url="http://tracking.test:5000"),
        sqlite,
    ]


def _sqlite_uri(db: Path) -> str:
    """The URI text of a database path, without the checks `SqliteStore` makes."""
    return f"sqlite:///{db.as_posix()}"


def _rejection(build: Callable[[], object]) -> tuple[str, TrackingUriRejection]:
    with pytest.raises(TrackingUriError) as rejected:
        build()
    return rejected.value.uri, rejected.value.reason


def test_an_unusable_uri_is_rejected_with_its_reason() -> None:
    expected = {
        "file:///srv/mlruns": TrackingUriRejection.UNSUPPORTED_SCHEME,
        "localhost:5000": TrackingUriRejection.UNSUPPORTED_SCHEME,
        "http://": TrackingUriRejection.MISSING_HOST,
        "sqlite:///:memory:": TrackingUriRejection.IN_MEMORY_DATABASE,
        "sqlite://": TrackingUriRejection.MISSING_DATABASE_PATH,
        "sqlite:///mlruns/mlflow.db": TrackingUriRejection.RELATIVE_DATABASE_PATH,
        "sqlite:///.": TrackingUriRejection.RELATIVE_DATABASE_PATH,
        _sqlite_uri(FILESYSTEM_ROOT): TrackingUriRejection.ROOT_DATABASE_PATH,
        _sqlite_uri(FILESYSTEM_ROOT / ".."): TrackingUriRejection.PARENT_SEGMENT,
        f"{_sqlite_uri(OUTPUT_ROOT / 'mlflow.db')}?mode=ro": TrackingUriRejection.SQLITE_QUERY,
    }

    assert [_rejection(lambda uri=uri: parse_tracking_store(uri)) for uri in expected] == list(
        expected.items()
    )


def test_a_store_built_in_memory_keeps_the_same_rules() -> None:
    builds: list[Callable[[], TrackingStore]] = [
        lambda: ServerStore(url="http://tracking.test/"),
        lambda: ServerStore(url=" http://tracking.test "),
        lambda: SqliteStore(db=Path("mlruns/mlflow.db")),
    ]

    assert [_rejection(build) for build in builds] == [
        ("http://tracking.test/", TrackingUriRejection.TRAILING_SLASH),
        (" http://tracking.test ", TrackingUriRejection.SURROUNDING_WHITESPACE),
        ("sqlite:///mlruns/mlflow.db", TrackingUriRejection.RELATIVE_DATABASE_PATH),
    ]
