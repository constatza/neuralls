"""What a checkout's ``dvc.lock`` records of its stages: the md5 of each dep and out.

A publish logs the entries of its case's stages beside the session, so the session names the
exact inputs and outputs its results were recorded with, whatever commit later holds the lock.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from neuralls.domain.pipeline.stage import StageName


@dataclass(frozen=True, slots=True)
class LockedFile:
    """A dep or out of a locked stage, as ``dvc.lock`` spells it.

    Attributes:
        path: The path as the stage declares it: relative to the checkout, or absolute for a
            file outside it.
        md5: Its DVC md5; a directory's ends in ``.dir``.
    """

    path: str
    md5: str


@dataclass(frozen=True, slots=True)
class LockedStage:
    """One stage's entry of ``dvc.lock``: the md5 of every dep and out it last ran with."""

    deps: tuple[LockedFile, ...]
    outs: tuple[LockedFile, ...]


@dataclass(frozen=True, slots=True)
class DvcLock:
    """The stages a ``dvc.lock`` records, by name."""

    stages: Mapping[StageName, LockedStage]

    def restricted_to(self, names: Iterable[StageName]) -> DvcLock:
        """The entries of ``names`` this lock records; a name it does not record is left out.

        Example:
            A lock of ``compare-a-b-m`` and ``compare-c-d-m`` restricted to
            ``[compare-a-b-m, report-a-b]`` holds ``compare-a-b-m`` alone.
        """
        wanted = frozenset(names)
        return DvcLock({name: stage for name, stage in self.stages.items() if name in wanted})


@dataclass(frozen=True, slots=True)
class NoLockFile:
    """The checkout has no ``dvc.lock``: no stage of it has run there."""


type CheckoutLock = DvcLock | NoLockFile
"""A checkout's ``dvc.lock``, or its absence."""
