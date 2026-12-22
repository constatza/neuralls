"""The revision a result records, and the commit whose ``dvc.lock`` a publish names.

On the run branch, ``dvc.lock`` and the stage outs (``results/``, ``reports/``, ``timings/``)
change with every run, so ``git describe --dirty`` would mark every result dirty. Only a change
to what a stage executes or reads as its definition (the package source, the configs, the
rendered pipeline and ``dvc.yaml``, and the dependency pins) makes the commit an unfaithful
name for the code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Final

from neuralls.shared.runtime_environment import CheckoutRevision, CleanRevision, DirtyRevision

CODE_PATHS: Final = frozenset(
    {"src", "configs", "pipeline", "dvc.yaml", "pyproject.toml", "uv.lock"}
)
"""Top-level checkout entries whose change marks a revision dirty."""

DVC_LOCK_FILENAME: Final = "dvc.lock"
"""The lock file, at the checkout root, that records every stage's deps and outs."""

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


def checkout_revision_of(head: str, porcelain: Sequence[str]) -> CheckoutRevision:
    """``head``, dirty when a porcelain line names a path under `CODE_PATHS`.

    Args:
        head: The commit ``git rev-parse HEAD`` prints.
        porcelain: The lines ``git status --porcelain`` prints, paths relative to the checkout.

    Example:
        ``checkout_revision_of("ab12", [" M src/a.py"])`` is ``DirtyRevision("ab12")``;
        ``checkout_revision_of("ab12", [" M dvc.lock", "?? results/x/"])`` is
        ``CleanRevision("ab12")``.
    """
    dirty = any(_is_code_path(path) for line in porcelain for path in _porcelain_paths(line))
    return DirtyRevision(head) if dirty else CleanRevision(head)


@dataclass(frozen=True, slots=True)
class LockAt:
    """``dvc.lock`` is tracked and equal to the one ``commit`` holds.

    Attributes:
        commit: The checkout's commit, whose ``dvc.lock`` records the published results.
    """

    commit: str


@dataclass(frozen=True, slots=True)
class LockModified:
    """``dvc.lock`` is tracked, but differs from the commit's (changed, staged or deleted)."""


@dataclass(frozen=True, slots=True)
class NoTrackedLock:
    """git tracks no ``dvc.lock``: on ``main``, which never commits it, or before a first lock commit."""


type LockCommit = LockAt | LockModified | NoTrackedLock
"""Which commit holds the ``dvc.lock`` a published report's results were recorded in."""


def lock_commit_of(head: str, tracked: Sequence[str], lock_status: Sequence[str]) -> LockCommit:
    """Which commit's ``dvc.lock`` the checkout's results are recorded in.

    Args:
        head: The commit ``git rev-parse HEAD`` prints.
        tracked: The lines ``git ls-files -- dvc.lock`` prints: none when git does not track it.
        lock_status: The lines ``git status --porcelain -- dvc.lock`` prints: none when the
            working ``dvc.lock`` is the commit's.

    Example:
        ``lock_commit_of("ab12", ["dvc.lock"], [])`` is ``LockAt("ab12")``;
        ``lock_commit_of("ab12", ["dvc.lock"], [" M dvc.lock"])`` is ``LockModified()``;
        ``lock_commit_of("ab12", [], [])`` is ``NoTrackedLock()``.
    """
    if not tracked:
        return NoTrackedLock()
    if lock_status:
        return LockModified()
    return LockAt(head)
