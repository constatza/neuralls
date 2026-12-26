"""Whether a directory in the checkout is still the out its experiment's ``dvc.lock`` records.

A report edited by hand, or a result written by a command DVC did not run, lies where the
stage's out does and reads as well as one. Only the md5 DVC recorded when the stage ran tells
them apart, so a publish ships a directory only when it has that md5.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from neuralls.domain.pipeline.lock import DvcLock
from neuralls.domain.pipeline.stage import StageAddress, StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import experiment_file, experiment_lock
from neuralls.platform.dvc_hash import dvc_md5


@dataclass(frozen=True, slots=True)
class StageOut:
    """An out of one stage of an experiment.

    Attributes:
        key: The experiment.
        stage: The stage that writes it.
        path: The out, relative to the checkout.
    """

    key: CaseConfigKey
    stage: StageName
    path: PurePosixPath

    def stage_address(self) -> str:
        """The stage as DVC's commands take it, from the checkout root."""
        return StageAddress(experiment_file(self.key), self.stage).render()


@dataclass(frozen=True, slots=True)
class LockedOut:
    """An out its experiment's lock records.

    Attributes:
        out: The out.
        md5: The md5 the lock records for it.
    """

    out: StageOut
    md5: str


class UnlockedOutError(ValueError):
    """The experiment's lock does not record the out: its stage never ran under DVC.

    Attributes:
        out: The out.
    """

    def __init__(self, out: StageOut) -> None:
        self.out = out
        super().__init__(
            f"'{experiment_lock(out.key).render()}' records no out '{out.path}' of a stage "
            f"'{out.stage.value}', so DVC did not write it; run `neuralls run {out.key}` before "
            "publishing"
        )


class AbsentOutError(ValueError):
    """The lock records the out, but it is not in the checkout.

    Attributes:
        out: The out.
    """

    def __init__(self, out: StageOut) -> None:
        self.out = out
        super().__init__(
            f"'{out.path}' is not in the checkout; fetch it with "
            f"`dvc pull {out.stage_address()}` before publishing"
        )


class ChangedOutError(ValueError):
    """The directory in the checkout is not the out the lock records.

    Attributes:
        out: The out.
        locked: The md5 the lock records.
        actual: The md5 of what lies there now.
    """

    def __init__(self, out: StageOut, locked: str, actual: str) -> None:
        self.out = out
        self.locked = locked
        self.actual = actual
        super().__init__(
            f"'{out.path}' is not the out its dvc.lock records ({locked} recorded, {actual} "
            f"now); before publishing, run `neuralls run {out.key}` to write it again, or "
            f"`dvc checkout --force {out.stage_address()}` to restore the recorded one"
        )


def locked_out(out: StageOut, lock: DvcLock) -> LockedOut:
    """``out`` with the md5 ``lock`` records; it reads nothing of the checkout.

    Raises:
        UnlockedOutError: ``lock`` has no entry of the stage, or one without this out.
    """
    md5 = lock.out_md5(out.stage, out.path.as_posix())
    if md5 is None:
        raise UnlockedOutError(out)
    return LockedOut(out, md5)


def locked_directory(locked: LockedOut, checkout: Path) -> Path:
    """The directory of ``locked`` in ``checkout``, holding exactly what its lock records.

    Raises:
        AbsentOutError: Nothing is at the out's path.
        ChangedOutError: Its md5 is not the recorded one.
        DvcNotInstalledError: The environment has no DVC to compute the md5 with.
    """
    directory = checkout / locked.out.path
    if not directory.exists():
        raise AbsentOutError(locked.out)
    actual = dvc_md5(directory)
    if actual != locked.md5:
        raise ChangedOutError(locked.out, locked.md5, actual)
    return directory
