"""Start the DVC installed beside this interpreter and wait for it, through a Ctrl-C too."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import sysconfig
from collections.abc import Generator
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Final

_DVC_MODULE: Final = "dvc"
_PATH: Final = "PATH"


class DvcNotInstalledError(RuntimeError):
    """The running environment has no DVC, which only the ``pipeline`` dependency group installs."""

    def __init__(self) -> None:
        super().__init__(
            f"DVC is not installed in the environment of '{sys.executable}': "
            "run `uv sync --group pipeline`."
        )


def _stage_environment() -> dict[str, str]:
    scripts = sysconfig.get_path("scripts")
    return {**os.environ, _PATH: os.pathsep.join((scripts, os.environ.get(_PATH, os.defpath)))}


@contextmanager
def _interrupt_left_to_the_child() -> Generator[None]:
    """Let a Ctrl-C stop only the child process, which this one goes on waiting for.

    The terminal sends the interrupt to both. ``subprocess`` would kill the child a quarter of a
    second later, and the stage DVC is still stopping would run on without it. The handler must be
    a function: a child starts with an ignored signal ignored, but with a handled one at its
    default.
    """
    previous = signal.signal(signal.SIGINT, lambda _signal, _frame: None)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def run_dvc(arguments: tuple[str, ...], checkout: Path) -> int:
    """Run ``dvc <arguments>`` at the checkout's root, wait for it and return its exit code.

    DVC runs as a module of this interpreter, and this environment's scripts come first on its
    ``PATH``, so the ``neuralls`` of each stage's command is the one that started DVC. It is a
    child process, never an ``exec``: on Windows that would return to the caller at once and
    lose the exit code. A Ctrl-C is DVC's to handle: this waits until it has stopped.

    Raises:
        DvcNotInstalledError: The environment has no DVC.
    """
    if find_spec(_DVC_MODULE) is None:
        raise DvcNotInstalledError
    with _interrupt_left_to_the_child():
        return subprocess.run(
            [sys.executable, "-m", _DVC_MODULE, *arguments],
            cwd=checkout,
            env=_stage_environment(),
            check=False,
        ).returncode
