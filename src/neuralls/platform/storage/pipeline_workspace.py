"""The checkout's files, as the pipeline render reads and writes them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from neuralls.domain.pipeline.paths import RepoPath

_NEWLINE: Final = "\n"
"""Rendered files end lines with LF on every OS, so a Windows render matches a POSIX one."""


@dataclass(frozen=True, slots=True)
class FsPipelineWorkspace:
    """The files of the checkout at ``root``.

    Attributes:
        root: The checkout root, absolute.
    """

    root: Path

    def _path(self, path: RepoPath) -> Path:
        return self.root.joinpath(*path.path.parts)

    def read(self, path: RepoPath) -> str | None:
        """The text of the file at ``path`` (UTF-8, any line ending read as LF); None if absent."""
        file = self._path(path)
        if not file.is_file():
            return None
        return file.read_text(encoding="utf-8")

    def write(self, path: RepoPath, text: str) -> None:
        """Write ``text`` to ``path`` as UTF-8 with LF line endings, creating its directory."""
        file = self._path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8", newline=_NEWLINE)

    def delete(self, path: RepoPath) -> None:
        """Delete the file at ``path``."""
        self._path(path).unlink()

    def files_under(self, directory: RepoPath) -> tuple[RepoPath, ...]:
        """Every file below ``directory``, sorted; empty when it does not exist."""
        base = self._path(directory)
        return tuple(
            RepoPath(PurePosixPath(file.relative_to(self.root).as_posix()))
            for file in sorted(base.rglob("*"))
            if file.is_file()
        )
