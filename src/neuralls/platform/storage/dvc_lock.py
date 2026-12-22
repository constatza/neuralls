"""Read a checkout's ``dvc.lock``, and write the entries a publish logs.

``dvc.lock`` is DVC's file, so it is read as untrusted input: only each stage's deps and outs
with their md5 are kept, and the rest of an entry (its command, params, sizes) is ignored.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from neuralls.domain.pipeline.lock import CheckoutLock, DvcLock, LockedFile, LockedStage, NoLockFile
from neuralls.domain.pipeline.stage import StageName, StageNameError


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


def read_dvc_lock(path: Path) -> CheckoutLock:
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


def _encoded(files: tuple[LockedFile, ...]) -> list[dict[str, str]]:
    return [{"path": file.path, "md5": file.md5} for file in files]


def lock_document(lock: DvcLock) -> dict[str, object]:
    """The stages of ``lock`` as ``dvc.lock`` lays them out, with only paths and md5s.

    Example:
        ``{"stages": {"report-a-b": {"deps": [{"path": "results/a/b/m", "md5": "1f.dir"}],
        "outs": [{"path": "reports/a/b", "md5": "9c.dir"}]}}}``
    """
    return {
        "stages": {
            name.value: {
                "deps": _encoded(stage.deps),
                "outs": _encoded(stage.outs),
            }
            for name, stage in sorted(lock.stages.items(), key=lambda item: item[0].value)
        }
    }
