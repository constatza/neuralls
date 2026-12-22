"""Runtime package pins read from in-memory ``uv.lock`` text, and checked against an install."""

from __future__ import annotations

import pytest

from neuralls.composition.pipeline.runtime_versions import (
    GitPin,
    InstalledPin,
    MissingLockedPackageError,
    NotInstalled,
    PackagePin,
    ReleasePin,
    RuntimePackage,
    RuntimeVersionDriftError,
    RuntimeVersions,
    parse_runtime_versions_document,
    require_installed,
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
            ("lightning", "2.6.6"),
            ("optuna", "5.0.0"),
            ("pytorch-lightning", "2.6.6"),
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
        "lightning": {"version": "2.6.6"},
        "optuna": {"version": "5.0.0"},
        "pytorch-lightning": {"version": "2.6.6"},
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


_PINS = RuntimeVersions(
    (
        PackagePin(RuntimePackage.NUMPY, ReleasePin("2.3.5")),
        PackagePin(RuntimePackage.DLKIT, GitPin(_DLKIT_COMMIT)),
    )
)


def test_the_rendered_document_reads_back_as_its_pins() -> None:
    text = f'[numpy]\nversion = "2.3.5"\n\n[dlkit]\ncommit = "{_DLKIT_COMMIT}"\n'

    assert parse_runtime_versions_document(text) == _PINS


@pytest.mark.parametrize(
    ("installed", "drift"),
    [
        pytest.param({}, None, id="as-pinned"),
        pytest.param(
            {RuntimePackage.NUMPY: ReleasePin("2.4.0")},
            (RuntimePackage.NUMPY, ReleasePin("2.3.5"), ReleasePin("2.4.0")),
            id="other-release",
        ),
        pytest.param(
            {RuntimePackage.DLKIT: NotInstalled()},
            (RuntimePackage.DLKIT, GitPin(_DLKIT_COMMIT), NotInstalled()),
            id="git-pin-without-a-vcs-install",
        ),
    ],
)
def test_a_stage_refuses_an_install_other_than_its_pins(
    installed: dict[RuntimePackage, InstalledPin],
    drift: tuple[RuntimePackage, object, object] | None,
) -> None:
    def install(pin: PackagePin) -> InstalledPin:
        return installed.get(pin.package, pin.pin)

    if drift is None:
        require_installed(_PINS, install)
        return
    with pytest.raises(RuntimeVersionDriftError) as raised:
        require_installed(_PINS, install)
    assert (raised.value.package, raised.value.locked, raised.value.installed) == drift
