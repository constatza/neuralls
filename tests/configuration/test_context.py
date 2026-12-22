"""Pure tests of `anchor` and the path-expansion helpers: no disk, no ambient cwd or HOME."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dlkit.infrastructure.io import url_resolver
from yarl import URL

from neuralls.platform.config.context import (
    ConfigContext,
    RootNotConfiguredError,
    UnknownPlaceholderError,
    _uri_path,
    anchor,
    expand_config_glob,
)
from neuralls.platform.config.models.data_models import (
    SourceConfig,
)
from neuralls.platform.config.settings import NeurallsSettings, RootVariable

CONFIG_DIR = Path("cfg")
HOME_DIR = Path("home")
POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="posix path semantics")
WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="Windows path semantics")


def make_context(*, raw_dir: str | Path | None = Path("raw")) -> ConfigContext:
    """A context whose directories are all relative, so every result is a pure value."""
    # model_construct skips the after-validator that resolves roots against the process
    # working directory, so the relative roots stay exactly as written.
    settings = NeurallsSettings.model_construct(
        raw_dir=raw_dir,
        processed_dir=Path("processed"),
        output_dir=Path("output"),
    )
    return ConfigContext(
        config_path=CONFIG_DIR / "config.toml",
        settings=settings,
        home_dir=HOME_DIR,
    )


@pytest.fixture
def ctx() -> ConfigContext:
    return make_context()


ANCHORED = {
    "matrix.mtx": Path("cfg/matrix.mtx"),
    "a/../b": Path("cfg/b"),
    "./a//b/": Path("cfg/a/b"),
    "../up/x": Path("up/x"),
    "~": Path("home"),
    "~/a/../b": Path("home/b"),
    "${NEURALLS_RAW_DIR}/matrix.mtx": Path("cfg/raw/matrix.mtx"),
    "sqlite:///rel.db": Path("cfg/rel.db"),
    "file:x": Path("cfg/x"),
    "file:../x": Path("cfg/x"),
    "file:///a%20b/x": Path("/a b/x"),
    "/abs/a/../x": Path("/abs/x"),
    "file://localhost/abs/x": Path("/abs/x"),
    "file:////abs/x": Path("/abs/x"),
    "sqlite:////abs/mlflow.db": Path("/abs/mlflow.db"),
}


def _rejection(value: str, ctx: ConfigContext) -> str:
    with pytest.raises(ValueError) as error:
        anchor(value, ctx)
    return str(error.value)


@POSIX_ONLY
def test_anchor_gives_the_pure_path(ctx: ConfigContext) -> None:
    assert {value: anchor(value, ctx) for value in ANCHORED} == ANCHORED


def test_anchor_rejects_what_it_cannot_resolve_locally(ctx: ConfigContext) -> None:
    drive_relative = (
        "Drive-relative path 'C:x' is not supported: it depends on the current "
        "directory of that drive. Use 'C:/dir/file' or a path relative to the config file."
    )
    expected = {
        "~user/x": "Cannot expand '~user/x': only '~' and '~/...' are supported, not '~user'.",
        "file://host/x": (
            "File URL has non-empty host 'host': 'file://host/x'. "
            "Use file:///path (3 slashes) for a local file."
        ),
        "ftp://host/x": "Unsupported scheme for local resolution: ftp",
        "${GRAPH_CG_RAW_DIR}/matrix.mtx": (
            "Stale placeholder '${GRAPH_CG_RAW_DIR}' in config. "
            "Rename GRAPH_CG_* → NEURALLS_* (NEURALLS_RAW_DIR, NEURALLS_PROCESSED_DIR, NEURALLS_OUTPUT_DIR)."
        ),
        "C:x": drive_relative,
    }

    assert {value: _rejection(value, ctx) for value in expected} == expected


@POSIX_ONLY
def test_anchor_rejects_a_windows_absolute_path_on_posix(ctx: ConfigContext) -> None:
    values = [r"C:\x", r"\\server\share\x", "file:///C:/x"]

    assert [_rejection(value, ctx).startswith("Windows absolute path") for value in values] == [
        True
    ] * len(values)


@WINDOWS_ONLY
def test_anchor_follows_windows_path_semantics_on_windows(ctx: ConfigContext) -> None:
    message = (
        "Unix absolute path '/abs/x' cannot be used on Windows. "
        "Use a drive path such as 'C:/dir/file', a UNC path, or a path relative "
        "to the config file."
    )
    share = r"\\192.168.1.51\MGroup\matrix.txt"

    assert _rejection("/abs/x", ctx) == message
    assert anchor(r"~\x", ctx) == Path("home/x")
    assert str(anchor(share, ctx)) == share
    assert str(anchor("C:/data/../x", ctx)) == r"C:\x"


# `file://localhost/abs` is left out: dlkit rejects every file URL host, we accept localhost.
URI_PARITY_CASES = [
    "file:///abs/x",
    "file:////abs/x",
    "file:///a%20b/x",
    "file:x",
    "file:../x",
    "file:///C:/x",
    "sqlite:///rel.db",
    "sqlite:////abs/mlflow.db",
    "sqlite:///../rel.db",
    "sqlite:////a%20b.db",
]


def test_uri_path_matches_the_path_dlkit_extracts() -> None:
    def dlkit_path(uri: str) -> str:
        url = URL(uri)
        if url.scheme == "file":
            return url_resolver._file_path_from_url(url)
        return url_resolver._sqlite_path_from_url(url)

    assert [_uri_path(uri) for uri in URI_PARITY_CASES] == [
        dlkit_path(uri) for uri in URI_PARITY_CASES
    ]


def test_a_placeholder_naming_no_configured_root_is_rejected() -> None:
    cases = [
        ("${NEURALLS_UNKNOWN}/x", Path("raw"), UnknownPlaceholderError("NEURALLS_UNKNOWN")),
        ("${NEURALLS_FIGURES_DIR}/x", Path("raw"), UnknownPlaceholderError("NEURALLS_FIGURES_DIR")),
        ("${NEURALLS_RAW_DIR}/x", None, RootNotConfiguredError(RootVariable.RAW_DIR)),
    ]

    def raised(value: str, raw_dir: Path | None) -> ValueError:
        with pytest.raises(ValueError) as error:
            anchor(value, make_context(raw_dir=raw_dir))
        return error.value

    errors = [raised(value, raw_dir) for value, raw_dir, _ in cases]

    assert [(type(error), vars(error)) for error in errors] == [
        (type(expected), vars(expected)) for _, _, expected in cases
    ]


@POSIX_ONLY
def test_glob_anchors_only_the_prefix(ctx: ConfigContext) -> None:
    expected = {
        "data/*.mtx": Path("cfg/data/*.mtx"),
        "a/../data/**/x?.mtx": Path("cfg/data/**/x?.mtx"),
        "${NEURALLS_OUTPUT_DIR}/*.mtx": Path("cfg/output/*.mtx"),
        "~/runs/*/K[0-9].mtx": Path("home/runs/*/K[0-9].mtx"),
        "data/..*": Path("cfg/data/..*"),
        "file:///data/*.npz": Path("/data/*.npz"),
        "${NEURALLS_OUTPUT_DIR}*.mtx": Path("cfg/output*.mtx"),
    }

    assert {value: Path(expand_config_glob(value, ctx)) for value in expected} == expected


def test_a_validator_anchors_only_when_a_context_is_given(ctx: ConfigContext) -> None:
    payload = {"matrix_path": "workspace/../A.txt"}

    anchored = SourceConfig.model_validate(payload, context=ctx.as_pydantic_context())

    assert anchored.matrix_path == str(Path("cfg/A.txt"))
    assert SourceConfig.model_validate(payload).matrix_path == "workspace/../A.txt"
