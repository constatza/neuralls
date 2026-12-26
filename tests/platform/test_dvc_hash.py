"""The md5 of an out is the one DVC itself writes into ``dvc.lock``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from neuralls.domain.pipeline.lock import DvcLock
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.dvc_command import DvcNotInstalledError
from neuralls.platform.dvc_hash import dvc_md5
from neuralls.platform.storage.dvc_lock import read_dvc_lock

DVC_FILE = """\
stages:
  report:
    cmd: no command runs
    outs:
    - reports/toy
    - table.txt
"""
CRLF_TEXT = b"one\r\ntwo\r\n"
"""Hashed as it lies: DVC before version 3 hashed text with its line endings converted."""


@pytest.fixture
def outs(tmp_path: Path) -> tuple[Path, Path]:
    """A directory out of nested, empty, CRLF and non-ASCII-named files, and a file out."""
    report, table = tmp_path / "reports" / "toy", tmp_path / "table.txt"
    (report / "nested" / "deep").mkdir(parents=True)
    (report / "no_files").mkdir()
    (report / "empty.txt").write_bytes(b"")
    (report / "crlf.txt").write_bytes(CRLF_TEXT)
    (report / "nested.bin").write_bytes(bytes(range(256)))
    (report / "nested" / "deep" / "\u03c0 \u00e9.toml").write_bytes("a = '\u00fc'\n".encode())
    table.write_bytes(CRLF_TEXT)
    return report, table


def test_the_md5_is_the_one_dvc_locks(tmp_path: Path, outs: tuple[Path, Path]) -> None:
    pytest.importorskip("dvc")
    (tmp_path / "dvc.yaml").write_text(DVC_FILE, encoding="utf-8")
    environment = {**os.environ, "DVC_NO_ANALYTICS": "1", "DVC_SITE_CACHE_DIR": str(tmp_path / "s")}
    for arguments in (("init", "-q", "--no-scm"), ("commit", "-q", "-f")):
        subprocess.run(
            [sys.executable, "-m", "dvc", *arguments], cwd=tmp_path, env=environment, check=True
        )
    match read_dvc_lock(tmp_path / "dvc.lock"):
        case DvcLock() as lock:
            pass
        case missing:
            raise AssertionError(missing)

    names = ("reports/toy", "table.txt")
    assert [dvc_md5(path) for path in outs] == [
        lock.out_md5(StageName("report"), name) for name in names
    ]


def test_an_environment_without_dvc_names_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "dvc_data", None)

    with pytest.raises(DvcNotInstalledError):
        dvc_md5(tmp_path)
