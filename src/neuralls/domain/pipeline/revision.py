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

CODE_PATHS: Final = frozenset({"src", "configs", "pipeline", "pyproject.toml", "uv.lock"})
"""Top-level checkout entries whose change marks a revision dirty."""

DVC_LOCK_FILENAME: Final = "dvc.lock"
"""The name of the lock DVC writes beside each ``dvc.yaml``, recording its stages' deps and outs."""

_PORCELAIN_STATUS_WIDTH: Final = 3
"""``git status --porcelain`` lines start with two status letters and a space."""
_RENAME_ARROW: Final = " -> "
_QUOTE: Final = '"'


def _porcelain_paths(line: str) -> tuple[PurePosixPath, ...]:
    """The paths one ``git status --porcelain`` line names: both sides of a rename."""
    names = line[_PORCELAIN_STATUS_WIDTH:].split(_RENAME_ARROW)
    return tuple(PurePosixPath(name.strip(_QUOTE)) for name in names if name)


def _is_code_path(path: PurePosixPath) -> bool:
    """Whether a change to ``path`` changes what a stage runs.

    A ``dvc.lock`` lies among the rendered pipeline's files but is a record of a run, not code.
    """
    return bool(path.parts) and path.parts[0] in CODE_PATHS and path.name != DVC_LOCK_FILENAME


def checkout_revision_of(head: str, porcelain: Sequence[str]) -> CheckoutRevision:
    """``head``, dirty when a porcelain line names a path under `CODE_PATHS`.

    Args:
        head: The commit ``git rev-parse HEAD`` prints.
        porcelain: The lines ``git status --porcelain`` prints, paths relative to the checkout.

    Example:
        ``checkout_revision_of("ab12", [" M src/a.py"])`` is ``DirtyRevision("ab12")``;
        ``checkout_revision_of("ab12", [" M pipeline/data/dvc.lock", "?? results/x/"])`` is
        ``CleanRevision("ab12")``.
    """
    dirty = any(_is_code_path(path) for line in porcelain for path in _porcelain_paths(line))
    return DirtyRevision(head) if dirty else CleanRevision(head)


@dataclass(frozen=True, slots=True)
class LockAt:
    """The experiment's lock is tracked, and its lock and the data stages' are ``commit``'s.

    Attributes:
        commit: The checkout's commit, whose locks record the published results.
    """

    commit: str


@dataclass(frozen=True, slots=True)
class LockModified:
    """The experiment's lock is tracked, but one of the locks differs from the commit's."""


@dataclass(frozen=True, slots=True)
class NoTrackedLock:
    """git does not track the experiment's lock.

    So it is on ``main``, which commits none, and before a first lock commit.
    """


type LockCommit = LockAt | LockModified | NoTrackedLock
"""Which commit holds the locks a published report's results were recorded in."""


def lock_commit_of(
    head: str, experiment_lock: PurePosixPath, tracked: Sequence[str], lock_status: Sequence[str]
) -> LockCommit:
    """Which commit's locks an experiment's results are recorded in.

    Args:
        head: The commit ``git rev-parse HEAD`` prints.
        experiment_lock: The lock beside the experiment's ``dvc.yaml``.
        tracked: The lines ``git ls-files`` prints for that lock and the data stages' lock.
        lock_status: The lines ``git status --porcelain`` prints for the two: none when both
            are the commit's.

    Example:
        With the experiment lock ``e/dvc.lock`` and the data lock ``d/dvc.lock``, tracked
        ``["d/dvc.lock", "e/dvc.lock"]`` and no status line give ``LockAt(head)``, the status
        ``[" M d/dvc.lock"]`` gives ``LockModified()``, and tracked ``["d/dvc.lock"]`` gives
        ``NoTrackedLock()``.
    """
    if experiment_lock.as_posix() not in tracked:
        return NoTrackedLock()
    if lock_status:
        return LockModified()
    return LockAt(head)
