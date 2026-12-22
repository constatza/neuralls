"""Where MLflow tracking lives: a store value, and the one rule that picks it per session.

A `TrackingStore` holds its own invariants: a `SqliteStore` names an absolute database file
with no query string and no ``..`` segment, and a `ServerStore` an ``http`` or ``https`` URL
with a host, no trailing slash and no surrounding whitespace. Building
one that breaks them raises `TrackingUriError`, so every store in memory is usable. A tracking
URI arrives as text from the ``MLFLOW_TRACKING_URI`` variable or the stored profile;
`parse_tracking_store` picks its variant once, at that boundary, and rejects every other form,
a ``file:`` store included. `resolve_tracking` then picks the store of a session: the
variable, else the profile, else a sqlite database under the output root. No case config
names a store, so one machine tracks every case in the place its profile names.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from dlkit.infrastructure.io import url_resolver
from pydantic import PlainSerializer, PlainValidator

TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"
"""Process variable that overrides the profile's store for one shell or launcher."""

MLRUNS_DIRNAME = "mlruns"
"""Directory under the output root that holds the fallback database."""

DATABASE_FILENAME = "mlflow.db"
"""File name of the fallback sqlite database."""

ARTIFACTS_DIRNAME = "artifacts"
"""Directory of a sqlite store's artifacts, beside its database file."""

_SERVER_SCHEMES = frozenset({"http", "https"})
_SQLITE_SCHEME = "sqlite"
_SQLITE_PATH_PREFIX = "///"
_IN_MEMORY_DATABASE = ":memory:"
_QUERY_SEPARATOR = "?"
_PARENT_SEGMENT = ".."


class TrackingUriRejection(StrEnum):
    """Why a tracking URI names no usable store."""

    UNSUPPORTED_SCHEME = "only http://, https:// and sqlite:/// stores are supported"
    MISSING_HOST = "a server URL needs a host"
    TRAILING_SLASH = "a server URL must not end with a slash"
    SURROUNDING_WHITESPACE = "a server URL must not start or end with whitespace"
    MISSING_DATABASE_PATH = "a sqlite store needs a database file path after sqlite:///"
    IN_MEMORY_DATABASE = "an in-memory sqlite database keeps no runs"
    RELATIVE_DATABASE_PATH = "a sqlite database path must be absolute"
    PARENT_SEGMENT = "a sqlite database path must not contain '..' segments"
    ROOT_DATABASE_PATH = "a sqlite database path must name a file, not a filesystem root"
    SQLITE_QUERY = "a sqlite store takes no query string"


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


@dataclass(frozen=True, slots=True)
class SqliteStore:
    """A local sqlite tracking database.

    Attributes:
        db: Absolute path of the database file.

    Raises:
        TrackingUriError: When ``db`` names the in-memory database, is relative (it would move
            with the working directory), carries a ``?`` query (MLflow would read it as
            connection options, not as part of the file name), has a ``..`` segment (dlkit
            refuses an absolute path that climbs) or is a filesystem root.
    """

    db: Path

    def __post_init__(self) -> None:
        r"""Reject an in-memory, relative, query-carrying, climbing or root-only database path.

        The relative check comes before the root check: ``Path(".")`` equals its own empty
        anchor. The query check reads only the parts after the anchor, so the ``?`` of a
        Windows extended-length path such as ``\\?\C:\x\m.db`` is not a query string.
        """
        if self.db.as_posix() == _IN_MEMORY_DATABASE:
            raise TrackingUriError(self._text(), TrackingUriRejection.IN_MEMORY_DATABASE)
        if not self.db.is_absolute():
            raise TrackingUriError(self._text(), TrackingUriRejection.RELATIVE_DATABASE_PATH)
        below_anchor = self.db.parts[1:]
        if any(_QUERY_SEPARATOR in part for part in below_anchor):
            raise TrackingUriError(self._text(), TrackingUriRejection.SQLITE_QUERY)
        if _PARENT_SEGMENT in below_anchor:
            raise TrackingUriError(self._text(), TrackingUriRejection.PARENT_SEGMENT)
        if self.db == Path(self.db.anchor):
            raise TrackingUriError(self._text(), TrackingUriRejection.ROOT_DATABASE_PATH)

    def _text(self) -> str:
        return f"{_SQLITE_SCHEME}:{_SQLITE_PATH_PREFIX}{self.db.as_posix()}"

    @property
    def uri(self) -> str:
        """The ``sqlite:///`` tracking URI MLflow opens."""
        return url_resolver.build_uri(self.db, scheme="sqlite")

    @property
    def artifact_root(self) -> Path:
        """Where new experiments keep artifacts: ``artifacts`` beside the database file.

        dlkit's sqlite backend derives the same root from the database path, and whichever of
        the two creates an experiment first fixes its artifact location, so both must agree:
        the fallback ``<output>/mlruns/mlflow.db`` keeps every experiment's artifacts in
        ``<output>/mlruns/artifacts``.
        """
        return self.db.parent / ARTIFACTS_DIRNAME


@dataclass(frozen=True, slots=True)
class ServerStore:
    """An MLflow tracking server; it decides where artifacts go.

    Attributes:
        url: ``http`` or ``https`` URL of the server with a host, without a trailing slash
            and without surrounding whitespace.

    Raises:
        TrackingUriError: When ``url`` breaks one of those rules.
    """

    url: str

    def __post_init__(self) -> None:
        """Reject a URL that is padded, not ``http``/``https``, hostless or ends with a slash."""
        if self.url != self.url.strip():
            raise TrackingUriError(self.url, TrackingUriRejection.SURROUNDING_WHITESPACE)
        parts = urlsplit(self.url)
        if parts.scheme.lower() not in _SERVER_SCHEMES:
            raise TrackingUriError(self.url, TrackingUriRejection.UNSUPPORTED_SCHEME)
        if not parts.hostname:
            raise TrackingUriError(self.url, TrackingUriRejection.MISSING_HOST)
        if self.url.endswith("/"):
            raise TrackingUriError(self.url, TrackingUriRejection.TRAILING_SLASH)

    @property
    def uri(self) -> str:
        """The tracking URI MLflow connects to."""
        return self.url


TrackingStore = SqliteStore | ServerStore


def parse_tracking_store(uri: str) -> TrackingStore:
    """Parse a tracking URI from the environment or the profile into its store.

    Picks the variant from the scheme; the store itself checks the rest. A rejection names
    the URI as written, so the message points at the text to fix.

    Example:
        >>> parse_tracking_store("http://localhost:5000/")
        ServerStore(url='http://localhost:5000')

    Raises:
        TrackingUriError: When the URI names no usable store; ``reason`` says why.
    """
    text = uri.strip()
    try:
        return _store_variant(text)
    except TrackingUriError as rejected:
        raise TrackingUriError(text, rejected.reason) from None


def _store_variant(text: str) -> TrackingStore:
    scheme = urlsplit(text).scheme.lower()
    if scheme in _SERVER_SCHEMES:
        return ServerStore(url=text.rstrip("/"))
    if scheme != _SQLITE_SCHEME:
        raise TrackingUriError(text, TrackingUriRejection.UNSUPPORTED_SCHEME)
    _, _, rest = text.partition(":")
    database = rest.removeprefix(_SQLITE_PATH_PREFIX)
    if not rest.startswith(_SQLITE_PATH_PREFIX) or not database:
        raise TrackingUriError(text, TrackingUriRejection.MISSING_DATABASE_PATH)
    return SqliteStore(db=Path(database))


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


def _store_from_config(value: object) -> TrackingStore:
    """Parse a URI read from a config file; a store built in memory passes through.

    Nothing else is a store: a table such as ``{db = "..."}`` is rejected instead of being
    built field by field.
    """
    match value:
        case str():
            return parse_tracking_store(value)
        case SqliteStore() | ServerStore():
            return value
        case _:
            raise ValueError(
                f"a tracking store is written as its URI text, got {type(value).__name__}"
            )


def _store_uri(store: TrackingStore) -> str:
    return store.uri


TrackingUri = Annotated[
    TrackingStore,
    PlainValidator(_store_from_config),
    PlainSerializer(_store_uri, return_type=str),
]
"""A store in a config model: parsed from its URI text, written back as that text."""
