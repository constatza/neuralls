"""Read a checkout's ``dvc.lock`` files, and write the entries a publish logs.

``dvc.lock`` is DVC's file, so it is read as untrusted input: only each stage's deps and outs
with their md5 are kept, and the rest of an entry (its command, params, sizes) is ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import assert_never

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from neuralls.domain.pipeline.lock import (
    DvcLock,
    ExperimentLocks,
    LockedFile,
    LockedStage,
    LockFile,
    NoLockFile,
)
from neuralls.domain.pipeline.stage import StageName, StageNameError
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import DATA_LOCK, experiment_lock


class InvalidDvcLockError(ValueError):
    """A ``dvc.lock`` that is not DVC's lock document.

    Attributes:
        path: The file.
        detail: What is wrong with it.
    """

    def __init__(self, path: Path, detail: str) -> None:
        super().__init__(f"'{path}' is not a DVC lock file ({detail})")
        self.path = path
        self.detail = detail


class NoExperimentLockError(ValueError):
    """An experiment has no ``dvc.lock``: DVC ran no stage of it in this checkout.

    Attributes:
        key: The experiment.
    """

    def __init__(self, key: CaseConfigKey) -> None:
        super().__init__(
            f"'{experiment_lock(key).render()}' does not exist, so DVC recorded no output of "
            f"{key}; run `neuralls run {key}` first"
        )
        self.key = key


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _LockedFile(_Model):
    path: str
    md5: str


class _LockedStage(_Model):
    deps: tuple[_LockedFile, ...] = ()
    outs: tuple[_LockedFile, ...] = ()


class _Lock(_Model):
    stages: dict[str, _LockedStage]


def _files(files: tuple[_LockedFile, ...]) -> tuple[LockedFile, ...]:
    return tuple(LockedFile(file.path, file.md5) for file in files)


def read_dvc_lock(path: Path) -> LockFile:
    """The stages ``path`` records, or `NoLockFile` when there is no such file.

    Raises:
        InvalidDvcLockError: The file is no YAML, or a stage, dep or out lacks a field.
    """
    if not path.is_file():
        return NoLockFile()
    try:
        document = _Lock.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        stages = {
            StageName(name): LockedStage(_files(stage.deps), _files(stage.outs))
            for name, stage in document.stages.items()
        }
    except (yaml.YAMLError, ValidationError, StageNameError) as error:
        raise InvalidDvcLockError(path, str(error)) from error
    return DvcLock(stages)


def read_experiment_locks(checkout: Path, key: CaseConfigKey) -> ExperimentLocks:
    """The locks of the experiment ``key`` and of the data stages in ``checkout``.

    Raises:
        NoExperimentLockError: The experiment has no lock.
        InvalidDvcLockError: One of the two is not DVC's lock document.
    """
    match read_dvc_lock(checkout.joinpath(*experiment_lock(key).path.parts)):
        case DvcLock() as experiment:
            data = read_dvc_lock(checkout.joinpath(*DATA_LOCK.path.parts))
            return ExperimentLocks(experiment, data)
        case NoLockFile():
            raise NoExperimentLockError(key)
        case unreachable:
            assert_never(unreachable)


def _encoded(files: tuple[LockedFile, ...]) -> list[dict[str, str]]:
    return [{"path": file.path, "md5": file.md5} for file in files]


def _stages_document(lock: LockFile) -> dict[str, object]:
    match lock:
        case DvcLock(stages=stages):
            return {
                name.value: {"deps": _encoded(stage.deps), "outs": _encoded(stage.outs)}
                for name, stage in sorted(stages.items(), key=lambda item: item[0].value)
            }
        case NoLockFile():
            return {}
        case unreachable:
            assert_never(unreachable)


def locks_document(locks: ExperimentLocks) -> dict[str, object]:
    """The stages of ``locks``, each lock's laid out as ``dvc.lock`` does, only paths and md5s.

    Example:
        ``{"experiment": {"report": {"deps": [{"path": "results/a/b/compare/m",
        "md5": "1f.dir"}], "outs": [{"path": "reports/a/b", "md5": "9c.dir"}]}}, "data": {}}``
    """
    return {
        "experiment": _stages_document(locks.experiment),
        "data": _stages_document(locks.data),
    }
