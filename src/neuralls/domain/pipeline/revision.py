"""The revision a result records: the checkout's commit, marked dirty only by a code change.

On the run branch, ``dvc.lock`` and the stage outs (``results/``, ``reports/``, ``timings/``)
change with every run, so ``git describe --dirty`` would mark every result dirty. Only a change
to what a stage executes or reads as its definition (the package source, the configs, the
rendered pipeline and the dependency pins) makes the commit an unfaithful name for the code.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Final

DIRTY_SUFFIX: Final = "-dirty"
"""Appended to the commit when a code path differs from it."""

CODE_PATHS: Final = frozenset({"src", "configs", "pipeline", "pyproject.toml", "uv.lock"})
"""Top-level checkout entries whose change marks a revision dirty."""

_PORCELAIN_STATUS_WIDTH: Final = 3
"""``git status --porcelain`` lines start with two status letters and a space."""
_RENAME_ARROW: Final = " -> "
_QUOTE: Final = '"'


def _porcelain_paths(line: str) -> tuple[PurePosixPath, ...]:
    """The paths one ``git status --porcelain`` line names: both sides of a rename."""
    names = line[_PORCELAIN_STATUS_WIDTH:].split(_RENAME_ARROW)
    return tuple(PurePosixPath(name.strip(_QUOTE)) for name in names if name)


def _is_code_path(path: PurePosixPath) -> bool:
    return bool(path.parts) and path.parts[0] in CODE_PATHS


def checkout_revision_of(head: str, porcelain: Sequence[str]) -> str:
    """``head``, with `DIRTY_SUFFIX` when a porcelain line names a path under `CODE_PATHS`.

    Args:
        head: The commit ``git rev-parse HEAD`` prints.
        porcelain: The lines ``git status --porcelain`` prints, paths relative to the checkout.

    Example:
        ``checkout_revision_of("ab12", [" M src/a.py"])`` is ``"ab12-dirty"``;
        ``checkout_revision_of("ab12", [" M dvc.lock", "?? results/x/"])`` is ``"ab12"``.
    """
    dirty = any(_is_code_path(path) for line in porcelain for path in _porcelain_paths(line))
    return f"{head}{DIRTY_SUFFIX}" if dirty else head
