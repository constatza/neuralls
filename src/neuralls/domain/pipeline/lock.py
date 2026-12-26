"""What a checkout's ``dvc.lock`` files record of its stages: the md5 of each dep and out.

DVC keeps one lock beside each ``dvc.yaml``. A publish logs the entries of its experiment's
stages, and of the data stages they read, beside the session, so the session names the
exact inputs and outputs its results were recorded with, whatever commit later holds the lock.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import assert_never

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
    """The stages one ``dvc.lock`` records, by name."""

    stages: Mapping[StageName, LockedStage]

    def restricted_to(self, names: Iterable[StageName]) -> DvcLock:
        """The entries of ``names`` this lock records; a name it does not record is left out.

        Example:
            A lock of ``compare-m`` and ``compare-n`` restricted to ``[compare-m, report]``
            holds ``compare-m`` alone.
        """
        wanted = frozenset(names)
        return DvcLock({name: stage for name, stage in self.stages.items() if name in wanted})

    def writing(self, paths: Iterable[str]) -> DvcLock:
        """The entries with an out among ``paths``.

        Example:
            A lock whose ``dataset-d`` wrote ``timings/datasets/d.toml`` keeps that stage for
            ``["timings/datasets/d.toml", "configs/x.toml"]`` and drops every other one.
        """
        wanted = frozenset(paths)
        return DvcLock(
            {
                name: stage
                for name, stage in self.stages.items()
                if any(out.path in wanted for out in stage.outs)
            }
        )

    def out_md5(self, stage: StageName, path: str) -> str | None:
        """The md5 recorded for the out ``path`` of ``stage``, or ``None`` when there is none.

        There is none when the lock has no entry of the stage, or one without this out.

        Example:
            A lock whose ``report`` wrote ``reports/a/b`` answers for that stage and path, and
            has ``None`` for ``report`` with ``reports/a/c``.
        """
        entry = self.stages.get(stage)
        if entry is None:
            return None
        return next((out.md5 for out in entry.outs if out.path == path), None)

    def dep_paths(self) -> frozenset[str]:
        """Every path a stage of this lock read."""
        return frozenset(dep.path for stage in self.stages.values() for dep in stage.deps)


@dataclass(frozen=True, slots=True)
class NoLockFile:
    """There is no ``dvc.lock`` beside a ``dvc.yaml``: no stage of it has run in the checkout."""


type LockFile = DvcLock | NoLockFile
"""The ``dvc.lock`` beside one ``dvc.yaml``, or its absence."""


@dataclass(frozen=True, slots=True)
class NewerInput:
    """A dep one locked stage read before another wrote it again.

    Attributes:
        reader: The stage that ran with the older content.
        writer: The stage whose out has other content since.
        path: The dep, as both entries spell it.
    """

    reader: StageName
    writer: StageName
    path: str


@dataclass(frozen=True, slots=True)
class ExperimentLocks:
    """What the checkout's locks record of one experiment and the data it reads.

    Attributes:
        experiment: The lock beside the experiment's ``dvc.yaml``. An experiment without one
            has run no stage, so there is nothing of it to pair with the data's.
        data: The lock beside the ``dvc.yaml`` of the data stages every experiment shares.
    """

    experiment: DvcLock
    data: LockFile

    def recording(self, stages: Iterable[StageName]) -> ExperimentLocks:
        """The entries of the experiment's ``stages`` and of the data stages whose outs they read.

        Every stage runs at the checkout root, so both locks spell one file alike.
        """
        experiment = self.experiment.restricted_to(stages)
        match self.data:
            case DvcLock() as lock:
                return ExperimentLocks(experiment, lock.writing(experiment.dep_paths()))
            case NoLockFile():
                return ExperimentLocks(experiment, NoLockFile())
            case unreachable:
                assert_never(unreachable)

    def first_newer_input(self, readers: Iterable[StageName]) -> NewerInput | None:
        """The first dep of ``readers``, in order, that its writer has since written again.

        ``None`` when every dep a locked stage writes, of the experiment or of the data, has the
        md5 that stage's entry records. DVC spells a path alike as a dep and as an out, one under
        a data root too. A stage the experiment's lock does not record has no dep here.

        Example:
            ``report`` read ``results/a/b/compare/m`` with md5 ``1.dir``; ``compare-m`` ran again
            and its entry records ``2.dir``. For ``[compare-m, report]`` the answer is
            ``NewerInput(report, compare-m, "results/a/b/compare/m")``.
        """
        written = [
            (out, writer)
            for lock in (self.experiment, self.data)
            if isinstance(lock, DvcLock)
            for writer, stage in lock.stages.items()
            for out in stage.outs
        ]
        return next(
            (
                NewerInput(reader, writer, dep.path)
                for reader in readers
                if (entry := self.experiment.stages.get(reader)) is not None
                for dep in entry.deps
                for out, writer in written
                if out.path == dep.path and out.md5 != dep.md5
            ),
            None,
        )
