"""Runtime package pins read from in-memory ``uv.lock`` text."""

from __future__ import annotations

import pytest

from neuralls.composition.pipeline.runtime_versions import (
    MissingLockedPackageError,
    RuntimePackage,
    runtime_versions,
    runtime_versions_document,
)

_DLKIT_COMMIT = "d4d759ee32253b05ac58fb9271a54c8d75932b96"


def _entry(name: str, version: str) -> str:
    return (
        f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
    )


@pytest.fixture
def lock_entries() -> dict[str, str]:
    """One lock entry per runtime package plus a dev tool, keyed by package name."""
    entries = {
        name: _entry(name, version)
        for name, version in (
            ("torch", "2.15.0+cu132"),
            ("torchalg", "0.5.0"),
            ("numpy", "2.3.5"),
            ("scipy", "1.18.1"),
            ("h5py", "3.16.0"),
            ("polars", "2.1.0"),
            ("pyarrow", "26.0.1"),
            ("ruff", "0.14.0"),
        )
    }
    entries["dlkit"] = (
        '[[package]]\nname = "dlkit"\nversion = "0.1.0a0"\n'
        "source = { git = "
        f'"https://github.com/constatza/dlkit.git?branch=develop#{_DLKIT_COMMIT}" }}\n'
    )
    return entries


def test_runtime_versions_pin_releases_and_git_commits(lock_entries: dict[str, str]) -> None:
    lock_text = "version = 1\n\n" + "\n".join(lock_entries.values())
    assert runtime_versions_document(runtime_versions(lock_text)) == {
        "torch": {"version": "2.15.0+cu132"},
        "torchalg": {"version": "0.5.0"},
        "dlkit": {"commit": _DLKIT_COMMIT},
        "numpy": {"version": "2.3.5"},
        "scipy": {"version": "1.18.1"},
        "h5py": {"version": "3.16.0"},
        "polars": {"version": "2.1.0"},
        "pyarrow": {"version": "26.0.1"},
    }


def test_missing_runtime_package_is_a_typed_error(lock_entries: dict[str, str]) -> None:
    lock_text = "\n".join(text for name, text in lock_entries.items() if name != "pyarrow")
    with pytest.raises(MissingLockedPackageError) as raised:
        runtime_versions(lock_text)
    assert raised.value.package is RuntimePackage.PYARROW
