"""A checkout's ``dvc.lock`` is read down to each stage's deps and outs with their md5."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.domain.pipeline.lock import DvcLock, LockedFile, LockedStage, NoLockFile
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.storage.dvc_lock import (
    InvalidDvcLockError,
    NoExperimentLockError,
    read_dvc_lock,
    read_experiment_locks,
)

LOCK_TEXT = """\
schema: '2.0'
stages:
  report:
    cmd: neuralls stage pipeline/experiments/cases/sweep/units/report.toml
    deps:
    - path: results/cases/sweep/compare/jacobi
      hash: md5
      md5: 1f.dir
      size: 120
      nfiles: 3
    params:
      pipeline/machine.yaml:
        machine.host: box
    outs:
    - path: reports/cases/sweep
      hash: md5
      md5: 9c.dir
      size: 400
      nfiles: 7
"""
"""A lock as DVC 3 writes it: commands, params, sizes and file counts beside the md5s."""

LOCK_WITHOUT_MD5 = """\
schema: '2.0'
stages:
  report:
    deps:
    - path: results/cases/sweep/compare/jacobi
"""


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    return tmp_path / "dvc.lock"


def test_a_lock_keeps_each_stage_deps_and_outs_with_their_md5(lock_path: Path) -> None:
    lock_path.write_text(LOCK_TEXT, encoding="utf-8")

    assert read_dvc_lock(lock_path) == DvcLock(
        {
            StageName("report"): LockedStage(
                (LockedFile("results/cases/sweep/compare/jacobi", "1f.dir"),),
                (LockedFile("reports/cases/sweep", "9c.dir"),),
            )
        }
    )


def test_a_checkout_without_a_lock_has_no_lock_file(lock_path: Path) -> None:
    assert read_dvc_lock(lock_path) == NoLockFile()


def test_an_experiment_without_a_lock_has_run_no_stage(tmp_path: Path) -> None:
    key = CaseConfigKey("cases", "sweep")

    with pytest.raises(NoExperimentLockError) as raised:
        read_experiment_locks(tmp_path, key)

    assert raised.value.key == key


def test_a_dep_without_its_md5_is_no_lock(lock_path: Path) -> None:
    lock_path.write_text(LOCK_WITHOUT_MD5, encoding="utf-8")

    with pytest.raises(InvalidDvcLockError) as raised:
        read_dvc_lock(lock_path)

    assert raised.value.path == lock_path
