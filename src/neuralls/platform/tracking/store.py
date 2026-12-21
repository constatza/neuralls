"""Where MLflow tracking lives: a parsed store, and the one rule that picks it per session.

A tracking URI arrives as text from the ``MLFLOW_TRACKING_URI`` variable or the stored
profile. `parse_tracking_store` turns it into a `TrackingStore` once, at that boundary, and
rejects every other form: a ``file:`` store, a relative sqlite path (it would move with the
working directory) and an in-memory database. `resolve_tracking` then picks the store of a
session: the variable, else the profile, else a sqlite database under the output root. No
case config names a store, so one machine tracks every case in the place its profile names.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from dlkit.infrastructure.io import url_resolver
from pydantic import BeforeValidator, PlainSerializer

TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"
"""Process variable that overrides the profile's store for one shell or launcher."""

MLRUNS_DIRNAME = "mlruns"
"""Directory under the output root that holds the fallback database."""

DATABASE_FILENAME = "mlflow.db"
"""File name of the fallback sqlite database."""

ARTIFACTS_DIRNAME = "mlartifacts"
"""Directory of a sqlite store's artifacts, beside its ``mlruns`` directory."""

_SERVER_SCHEMES = frozenset({"http", "https"})
_SQLITE_SCHEME = "sqlite"
_SQLITE_PATH_PREFIX = "///"
_IN_MEMORY_DATABASE = ":memory:"


@dataclass(frozen=True, slots=True)
class SqliteStore:
    """A local sqlite tracking database.

    Attributes:
        db: Absolute path of the database file.
    """

    db: Path

    @property
    def uri(self) -> str:
        """The ``sqlite:///`` tracking URI MLflow opens."""
        return url_resolver.build_uri(self.db, scheme="sqlite")

    @property
    def artifact_root(self) -> Path:
        """Where new experiments keep artifacts: ``mlartifacts`` beside the ``mlruns`` directory.

        A database outside an ``mlruns`` directory keeps its artifacts beside itself, so the
        fallback ``<output>/mlruns/mlflow.db`` stores them in ``<output>/mlartifacts``.
        """
        parent = self.db.parent
        root = parent.parent if parent.name == MLRUNS_DIRNAME else parent
        return root / ARTIFACTS_DIRNAME


@dataclass(frozen=True, slots=True)
class ServerStore:
    """An MLflow tracking server; it decides where artifacts go.

    Attributes:
        url: ``http`` or ``https`` URL of the server, without a trailing slash.
    """

    url: str

    @property
    def uri(self) -> str:
        """The tracking URI MLflow connects to."""
        return self.url


TrackingStore = SqliteStore | ServerStore


class TrackingUriRejection(StrEnum):
    """Why a tracking URI names no usable store."""

    UNSUPPORTED_SCHEME = "only http://, https:// and sqlite:/// stores are supported"
    MISSING_HOST = "a server URL needs a host"
    MISSING_DATABASE_PATH = "a sqlite store needs a database file path after sqlite:///"
    RELATIVE_DATABASE_PATH = "a sqlite database path must be absolute"


class TrackingUriError(ValueError):
    """A tracking URI that names no usable store.

    Attributes:
        uri: The rejected URI, without surrounding whitespace.
        reason: Why it was rejected.
    """

    def __init__(self, uri: str, reason: TrackingUriRejection) -> None:
        super().__init__(f"MLflow tracking URI {uri!r} is not usable: {reason}.")
        self.uri = uri
        self.reason = reason


def parse_tracking_store(uri: str) -> TrackingStore:
    """Parse a tracking URI from the environment or the profile into its store.

    Example:
        >>> parse_tracking_store("http://localhost:5000/")
        ServerStore(url='http://localhost:5000')

    Raises:
        TrackingUriError: When the URI names no usable store; ``reason`` says why.
    """
    text = uri.strip()
    scheme = urlsplit(text).scheme.lower()
    if scheme in _SERVER_SCHEMES:
        return _server_store(text)
    if scheme == _SQLITE_SCHEME:
        return _sqlite_store(text)
    raise TrackingUriError(text, TrackingUriRejection.UNSUPPORTED_SCHEME)


def _server_store(text: str) -> ServerStore:
    if not urlsplit(text).hostname:
        raise TrackingUriError(text, TrackingUriRejection.MISSING_HOST)
    return ServerStore(url=text.rstrip("/"))


def _sqlite_store(text: str) -> SqliteStore:
    _, _, rest = text.partition(":")
    database = rest.removeprefix(_SQLITE_PATH_PREFIX)
    if not rest.startswith(_SQLITE_PATH_PREFIX) or database in ("", _IN_MEMORY_DATABASE):
        raise TrackingUriError(text, TrackingUriRejection.MISSING_DATABASE_PATH)
    db = Path(database)
    if not db.is_absolute():
        raise TrackingUriError(text, TrackingUriRejection.RELATIVE_DATABASE_PATH)
    return SqliteStore(db=db)


class TrackingSource(StrEnum):
    """Which of the three places named a session's store."""

    FROM_ENV = TRACKING_URI_ENV_VAR
    FROM_PROFILE = "profile"
    FALLBACK = "sqlite fallback under the output root"


@dataclass(frozen=True, slots=True)
class ResolvedTracking:
    """The store a session tracks to, and the place that named it."""

    store: TrackingStore
    source: TrackingSource

    def describe(self) -> str:
        """One line for logs and ``neuralls config show``."""
        return f"{self.store.uri} (from {self.source})"


def fallback_store(output_root: Path) -> SqliteStore:
    """The sqlite store a machine with no configured store uses: ``<output>/mlruns/mlflow.db``."""
    return SqliteStore(db=output_root / MLRUNS_DIRNAME / DATABASE_FILENAME)


def resolve_tracking(
    *, env_uri: str | None, profile_store: TrackingStore | None, output_root: Path
) -> ResolvedTracking:
    """Pick a session's store: ``MLFLOW_TRACKING_URI``, else the profile, else the fallback.

    Args:
        env_uri: The ``MLFLOW_TRACKING_URI`` value; unset or blank defers to the profile.
        profile_store: The active profile's store, if it names one.
        output_root: Root of the fallback database.

    Raises:
        TrackingUriError: When ``env_uri`` names no usable store.
    """
    if env_uri is not None and env_uri.strip():
        return ResolvedTracking(parse_tracking_store(env_uri), TrackingSource.FROM_ENV)
    if profile_store is not None:
        return ResolvedTracking(profile_store, TrackingSource.FROM_PROFILE)
    return ResolvedTracking(fallback_store(output_root), TrackingSource.FALLBACK)


def _store_from_config(value: object) -> object:
    """Parse a URI read from a config file; a store built in memory passes through."""
    match value:
        case str():
            return parse_tracking_store(value)
        case _:
            return value


def _store_uri(store: TrackingStore) -> str:
    return store.uri


TrackingUri = Annotated[
    TrackingStore,
    BeforeValidator(_store_from_config),
    PlainSerializer(_store_uri, return_type=str),
]
"""A store in a config model: parsed from its URI text, written back as that text."""
