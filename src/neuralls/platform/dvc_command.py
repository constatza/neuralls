"""Start the DVC installed beside this interpreter."""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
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


def run_dvc(arguments: tuple[str, ...], checkout: Path) -> int:
    """Run ``dvc <arguments>`` at the checkout's root, wait for it and return its exit code.

    DVC runs as a module of this interpreter, and this environment's scripts come first on its
    ``PATH``, so the ``neuralls`` of each stage's command is the one that started DVC. It is a
    child process, never an ``exec``: on Windows that would return to the caller at once and
    lose the exit code.

    Raises:
        DvcNotInstalledError: The environment has no DVC.
    """
    if find_spec(_DVC_MODULE) is None:
        raise DvcNotInstalledError
    return subprocess.run(
        [sys.executable, "-m", _DVC_MODULE, *arguments],
        cwd=checkout,
        env=_stage_environment(),
        check=False,
    ).returncode
