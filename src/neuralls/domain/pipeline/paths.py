"""Paths a pipeline stage names: repository files and files under a machine's data roots.

A rendered ``dvc.yaml`` is committed and must be identical on every machine, so no path in it
is absolute. A repository path is relative to the checkout; a data path is relative to
one of the data roots and renders through DVC's ``${roots.<root>}`` interpolation, whose values
each machine writes to its own git-ignored vars file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath, PurePosixPath

_PARENT_SEGMENT = ".."
_WINDOWS_SEPARATOR = "\\"


class DataRoot(StrEnum):
    """A machine data root; its value is the key under ``roots`` in the vars file."""

    RAW = "raw"
    PROCESSED = "processed"
    OUTPUT = "output"
    ARCHIVE = "archive"


class PathRejection(StrEnum):
    """Why a path cannot appear in a rendered pipeline."""

    ABSOLUTE = "an absolute path differs between machines"
    PARENT_SEGMENT = "a '..' segment could leave the repository or the data root"
    EMPTY = "the path names no file"
    BACKSLASH = "a backslash is a Windows separator, not part of a POSIX segment"


class PipelinePathError(ValueError):
    """A path that cannot appear in a rendered pipeline.

    Attributes:
        path: The rejected path, as POSIX text.
        reason: Why it was rejected.
    """

    def __init__(self, path: str, reason: PathRejection) -> None:
        super().__init__(f"Pipeline path {path!r} is not usable: {reason}.")
        self.path = path
        self.reason = reason


def _validate_relative(path: PurePosixPath) -> None:
    text = path.as_posix()
    if path.is_absolute():
        raise PipelinePathError(text, PathRejection.ABSOLUTE)
    if not path.parts:
        raise PipelinePathError(text, PathRejection.EMPTY)
    if _PARENT_SEGMENT in path.parts:
        raise PipelinePathError(text, PathRejection.PARENT_SEGMENT)
    if _WINDOWS_SEPARATOR in text:
        raise PipelinePathError(text, PathRejection.BACKSLASH)


@dataclass(frozen=True, slots=True)
class RepoPath:
    """A file or directory inside the repository, relative to the checkout root.

    Attributes:
        path: Relative POSIX path with no ``..`` segment.

    Raises:
        PipelinePathError: When ``path`` is absolute, empty, has a ``..`` segment or a backslash.
    """

    path: PurePosixPath

    def __post_init__(self) -> None:
        """Reject an absolute, empty, climbing or backslashed path."""
        _validate_relative(self.path)

    def render(self) -> str:
        """Return the path as ``dvc.yaml`` spells it."""
        return self.path.as_posix()


@dataclass(frozen=True, slots=True)
class RootedPath:
    """A file or directory under a machine data root.

    Attributes:
        root: The data root it lives under.
        relative: Relative POSIX path below the root, with no ``..`` segment.

    Raises:
        PipelinePathError: When ``relative`` is absolute, empty, has a ``..`` segment or a
            backslash.
    """

    root: DataRoot
    relative: PurePosixPath

    def __post_init__(self) -> None:
        """Reject an absolute, empty, climbing or backslashed relative path."""
        _validate_relative(self.relative)

    def render(self) -> str:
        """Return the path as ``dvc.yaml`` spells it: ``${roots.<root>}/<relative>``."""
        return f"${{roots.{self.root.value}}}/{self.relative.as_posix()}"


def posix_below(path: PurePath, root: PurePath) -> PurePosixPath:
    """``path`` relative to ``root``, as POSIX segments; lexical, reads no disk.

    Raises:
        ValueError: ``path`` is not under ``root``.
    """
    return PurePosixPath(path.relative_to(root).as_posix())


def repo_path(path: PurePath, checkout: PurePath) -> RepoPath:
    """The absolute ``path`` inside the checkout at ``checkout``, relative to it.

    Raises:
        ValueError: ``path`` is not inside the checkout.
        PipelinePathError: ``path`` is the checkout itself.
    """
    return RepoPath(posix_below(path, checkout))
