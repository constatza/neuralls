"""``neuralls run`` ends when DVC has, however it ends."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SLOW_TO_STOP = """
import pathlib, signal, sys, time

def stop(*_):
    time.sleep(1.0)
    print("stopped", flush=True)
    sys.exit(42)

signal.signal(signal.SIGINT, stop)
pathlib.Path("started").touch()
time.sleep(60)
"""
"""A ``dvc`` that takes longer to stop than ``subprocess`` waits before it kills a child."""

RUN_DVC = """
import sys
from pathlib import Path
from neuralls.platform.dvc_command import run_dvc
sys.exit(run_dvc((), Path.cwd()))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows interrupts only a whole console")
def test_an_interrupt_waits_for_dvc_and_returns_its_exit_code(tmp_path: Path) -> None:
    """The interrupt goes to the process group, as a terminal's Ctrl-C does."""
    (tmp_path / "dvc.py").write_text(SLOW_TO_STOP, encoding="utf-8")
    with subprocess.Popen(
        [sys.executable, "-c", RUN_DVC],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        start_new_session=True,
    ) as run:
        while run.poll() is None and not (tmp_path / "started").exists():
            time.sleep(0.05)
        os.killpg(run.pid, signal.SIGINT)
        output, _ = run.communicate(timeout=30)

    assert (output, run.returncode) == ("stopped\n", 42)
