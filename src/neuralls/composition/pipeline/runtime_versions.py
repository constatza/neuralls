"""The versions of the runtime packages a stage's results depend on, read from ``uv.lock``.

Only the packages that compute or store results are recorded, so a bump of a development tool
(linter, test runner) reruns nothing. A registry package is recorded by its release version. A
git package is recorded by its locked commit: its version string stays the same across commits
(dlkit is ``0.1.0a0`` on every commit of its branch), so only the commit identifies its code.

``runtime_versions`` is pure over the lock text; ``read_runtime_versions`` is the shell.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, assert_never

from neuralls.shared.digest import Json

_PACKAGES_KEY = "package"
_NAME_KEY = "name"
_VERSION_KEY = "version"
_SOURCE_KEY = "source"
_REGISTRY_SOURCE = "registry"
_GIT_SOURCE = "git"
_COMMIT_SEPARATOR = "#"
_COMMIT_KEY = "commit"


class RuntimePackage(StrEnum):
    """A package whose version is a dependency of every stage that runs it."""

    TORCH = "torch"
    TORCHALG = "torchalg"
    DLKIT = "dlkit"
    NUMPY = "numpy"
    SCIPY = "scipy"
    H5PY = "h5py"
    POLARS = "polars"
    PYARROW = "pyarrow"


@dataclass(frozen=True, slots=True)
class ReleasePin:
    """A registry package, identified by its release version.

    Attributes:
        version: The locked version, e.g. ``2.3.5``.
    """

    version: str


@dataclass(frozen=True, slots=True)
class GitPin:
    """A git package, identified by its locked commit.

    Attributes:
        commit: The commit sha.
    """

    commit: str


type Pin = ReleasePin | GitPin


@dataclass(frozen=True, slots=True)
class PackagePin:
    """One runtime package and its pin.

    Attributes:
        package: The package.
        pin: Its locked release or commit.
    """

    package: RuntimePackage
    pin: Pin


@dataclass(frozen=True, slots=True)
class RuntimeVersions:
    """The pins of every ``RuntimePackage``.

    Attributes:
        packages: One pin per package, in ``RuntimePackage`` order.
    """

    packages: tuple[PackagePin, ...]


class MissingLockedPackageError(ValueError):
    """A runtime package that the lock does not list.

    Attributes:
        package: The package.
    """

    def __init__(self, package: RuntimePackage) -> None:
        super().__init__(f"uv.lock has no entry for {package.value!r}.")
        self.package = package


class AmbiguousLockedPackageError(ValueError):
    """A runtime package that the lock lists more than once (one per resolution fork).

    Attributes:
        package: The package.
        versions: The locked versions, in lock order.
    """

    def __init__(self, package: RuntimePackage, versions: tuple[str, ...]) -> None:
        super().__init__(f"uv.lock pins {package.value!r} more than once: {versions}.")
        self.package = package
        self.versions = versions


class UnsupportedPackageSourceError(ValueError):
    """A runtime package whose locked source does not identify its code.

    A local path or editable source can change without the lock changing, and a git source
    without a commit names no revision.

    Attributes:
        package: The package.
        source: The locked source as TOML-like text, e.g. ``{'editable': '../dlkit'}``.
    """

    def __init__(self, package: RuntimePackage, source: str) -> None:
        super().__init__(f"uv.lock source of {package.value!r} has no pin: {source}.")
        self.package = package
        self.source = source


def _pin(package: RuntimePackage, entry: Mapping[str, Any]) -> Pin:
    source: Mapping[str, Any] = entry.get(_SOURCE_KEY, {})
    if _REGISTRY_SOURCE in source:
        return ReleasePin(str(entry[_VERSION_KEY]))
    if _GIT_SOURCE in source:
        _, separator, commit = str(source[_GIT_SOURCE]).partition(_COMMIT_SEPARATOR)
        if separator and commit:
            return GitPin(commit)
    raise UnsupportedPackageSourceError(package, str(dict(source)))


def runtime_versions(lock_text: str) -> RuntimeVersions:
    """Return the pin of every runtime package in a ``uv.lock``.

    Args:
        lock_text: The ``uv.lock`` text.

    Returns:
        The pins, in ``RuntimePackage`` order.

    Raises:
        MissingLockedPackageError: When a runtime package has no lock entry.
        AmbiguousLockedPackageError: When it has more than one.
        UnsupportedPackageSourceError: When its source is neither a registry nor a pinned git
            commit.
    """
    entries: list[Mapping[str, Any]] = tomllib.loads(lock_text).get(_PACKAGES_KEY, [])
    pins: list[PackagePin] = []
    for package in RuntimePackage:
        matches = [entry for entry in entries if entry.get(_NAME_KEY) == package.value]
        match matches:
            case []:
                raise MissingLockedPackageError(package)
            case [entry]:
                pins.append(PackagePin(package, _pin(package, entry)))
            case _:
                versions = tuple(str(entry.get(_VERSION_KEY)) for entry in matches)
                raise AmbiguousLockedPackageError(package, versions)
    return RuntimeVersions(tuple(pins))


def _pin_entry(pin: Pin) -> Json:
    match pin:
        case ReleasePin(version=version):
            return {_VERSION_KEY: version}
        case GitPin(commit=commit):
            return {_COMMIT_KEY: commit}
        case unreachable:
            assert_never(unreachable)


def runtime_versions_document(versions: RuntimeVersions) -> Mapping[str, Json]:
    """Return the ``pipeline/runtime-versions.toml`` document of ``versions``.

    Args:
        versions: The runtime pins.

    Returns:
        One table per package: ``{version = ...}`` for a release, ``{commit = ...}`` for git.
    """
    return {pin.package.value: _pin_entry(pin.pin) for pin in versions.packages}


def read_runtime_versions(lock_path: Path) -> RuntimeVersions:
    """Read the runtime pins from the ``uv.lock`` at ``lock_path``.

    Args:
        lock_path: The checkout's ``uv.lock``.

    Returns:
        The pins, as ``runtime_versions`` returns them.
    """
    return runtime_versions(lock_path.read_text(encoding="utf-8"))
