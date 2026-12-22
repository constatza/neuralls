"""Tests for profile-based user config storage."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

import neuralls.platform.config.profile as profile_module
from neuralls.platform.config.profile import (
    PROFILE_ENV_VAR,
    TRACKING_URI_KEY,
    ProfileConfig,
    delete_profile,
    list_profiles,
    load_profile,
    save_profile,
)
from neuralls.platform.config.settings import load_case_settings
from neuralls.platform.config.tracking_store import ServerStore


def _configure_profile_path(monkeypatch: pytest.MonkeyPatch, config_file: Path) -> None:
    monkeypatch.setattr(profile_module, "USER_CONFIG_DIR", config_file.parent)
    monkeypatch.setattr(profile_module, "USER_CONFIG_FILE", config_file)


def _profile(raw_root: Path, processed_root: Path, output_root: Path) -> ProfileConfig:
    return ProfileConfig(
        raw_dir=raw_root,
        processed_dir=processed_root,
        output_dir=output_root,
    )


def test_saved_profiles_load_by_name_and_default(tmp_path: Path) -> None:
    config_file = tmp_path / "config.toml"
    default = _profile(tmp_path / "raw", tmp_path / "processed", tmp_path / "output")
    laptop = _profile(tmp_path / "raw2", tmp_path / "processed2", tmp_path / "output2")

    assert load_profile(_config_file=config_file) is None
    save_profile("default", default, _config_file=config_file)
    save_profile("laptop", laptop, _config_file=config_file)
    with pytest.raises(FileExistsError):
        save_profile("default", laptop, _config_file=config_file)
    with pytest.raises(ValueError):
        load_profile("desktop", _config_file=config_file)

    assert list_profiles(_config_file=config_file) == ["default", "laptop"]
    assert (
        load_profile(_config_file=config_file),
        load_profile("laptop", _config_file=config_file),
    ) == (
        default,
        laptop,
    )
    save_profile("default", laptop, overwrite=True, _config_file=config_file)
    assert load_profile(_config_file=config_file) == laptop


def test_delete_profile_removes_named_and_refuses_default(tmp_path: Path) -> None:
    config_file = tmp_path / "config.toml"
    save_profile(
        "default",
        _profile(tmp_path / "raw", tmp_path / "processed", tmp_path / "output"),
        _config_file=config_file,
    )
    save_profile(
        "laptop",
        _profile(tmp_path / "raw2", tmp_path / "processed2", tmp_path / "output2"),
        _config_file=config_file,
    )

    delete_profile("laptop", _config_file=config_file)
    assert list_profiles(_config_file=config_file) == ["default"]

    with pytest.raises(ValueError):
        delete_profile("default", _config_file=config_file)


@pytest.fixture
def home_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def _saved_profile(config_file: Path, raw: str, processed: str, output: str) -> None:
    save_profile(
        "default",
        ProfileConfig(raw_dir=raw, processed_dir=processed, output_dir=output),
        _config_file=config_file,
    )


def _set_root_env(monkeypatch: pytest.MonkeyPatch, raw: str, processed: str, output: str) -> None:
    monkeypatch.setenv("NEURALLS_RAW_DIR", raw)
    monkeypatch.setenv("NEURALLS_PROCESSED_DIR", processed)
    monkeypatch.setenv("NEURALLS_OUTPUT_DIR", output)


Roots = tuple[Path | None, Path | None, Path | None]
"""The (raw, processed, output) roots a source yields."""


@dataclass(frozen=True, slots=True)
class _RootsSource:
    """One way of loading raw/processed/output strings as roots: a stored profile or settings."""

    load: Callable[[Path, pytest.MonkeyPatch, str, str, str], Roots]
    processed_label: str


def _load_profile_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str, processed: str, output: str
) -> Roots:
    config_file = tmp_path / "config.toml"
    _saved_profile(config_file, raw, processed, output)
    loaded = load_profile(_config_file=config_file)
    if loaded is None:
        raise LookupError(config_file)
    return (loaded.raw_dir, loaded.processed_dir, loaded.output_dir)


def _load_settings_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str, processed: str, output: str
) -> Roots:
    _configure_profile_path(monkeypatch, tmp_path / "absent.toml")
    _set_root_env(monkeypatch, raw, processed, output)
    settings = load_case_settings()
    return (settings.raw_dir, settings.processed_dir, settings.output_dir)


ROOTS_SOURCES = {
    "profile": _RootsSource(_load_profile_roots, "processed_dir"),
    "settings": _RootsSource(_load_settings_roots, "NEURALLS_PROCESSED_DIR"),
}


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="stdlib expanduser prefers USERPROFILE over HOME on Windows",
)
def test_load_expands_tilde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home_dir: Path
) -> None:
    loaded = {
        name: source.load(tmp_path, monkeypatch, "~/raw", "~/processed", "~/output")
        for name, source in ROOTS_SOURCES.items()
    }

    assert loaded == dict.fromkeys(
        ROOTS_SOURCES, (home_dir / "raw", home_dir / "processed", home_dir / "output")
    )


def test_load_rejects_relative_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for source in ROOTS_SOURCES.values():
        with pytest.raises(ValueError, match=source.processed_label):
            source.load(
                tmp_path, monkeypatch, str(tmp_path / "raw"), "processed", str(tmp_path / "output")
            )


def test_a_profile_reads_its_store_from_the_tracking_uri_key_only() -> None:
    roots = {"processed_dir": "processed", "output_dir": "output"}
    store = ServerStore("http://tracking.test")

    config = ProfileConfig.model_validate({**roots, TRACKING_URI_KEY: store})
    with pytest.raises(ValidationError) as rejected:
        ProfileConfig.model_validate({**roots, "tracking_store": store.uri})

    assert config.tracking_store == store
    assert [(error["loc"], error["type"]) for error in rejected.value.errors()] == [
        (("tracking_store",), "extra_forbidden")
    ]


def test_neuralls_profile_env_var_selects_named_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file = tmp_path / "config.toml"
    _configure_profile_path(monkeypatch, config_file)
    save_profile(
        "default",
        _profile(tmp_path / "raw", tmp_path / "processed", tmp_path / "output"),
        _config_file=config_file,
    )
    expected = _profile(tmp_path / "raw2", tmp_path / "processed2", tmp_path / "output2")
    save_profile("laptop", expected, _config_file=config_file)
    monkeypatch.setenv(PROFILE_ENV_VAR, "laptop")

    assert load_profile(_config_file=config_file) == expected
