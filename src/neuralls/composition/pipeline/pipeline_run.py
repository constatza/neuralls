"""``neuralls run``: find what an address names and start ``dvc repro`` on it.

It checks that the pipeline is what the configs render, because DVC reads only the rendered
files and would run an edited config's old stages. Everything after that is DVC's: it decides
what is stale, orders the stages and starts each as its own ``neuralls stage`` process.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Final

from neuralls.composition.pipeline.checkout_render import (
    check_rendered_checkout,
    working_checkout_root,
)
from neuralls.composition.pipeline.run_targets import StagesByFile, run_targets
from neuralls.composition.pipeline.workspace import WorkspaceDiff
from neuralls.platform.dvc_command import run_dvc
from neuralls.platform.storage.dvc_files import read_dvc_files

_REPRO: Final = "repro"
_GLOB_TARGETS: Final = "--glob"
_NO_RESTORED_RUNS: Final = "--no-run-cache"
"""DVC's run cache restores an earlier run's outs whenever a stage's deps match that run's, for
example after a config is reverted, so a report would join a months-old timing with fresh ones."""


class StalePipelineError(ValueError):
    """The rendered pipeline is not what the checkout's configs render.

    Attributes:
        diff: The files that differ.
    """

    def __init__(self, diff: WorkspaceDiff) -> None:
        files = "\n".join(diff.lines())
        super().__init__(
            f"The rendered pipeline is out of date: run `neuralls pipeline render`.\n{files}"
        )
        self.diff = diff


class ReproFlag(StrEnum):
    """The ``dvc repro`` flags ``neuralls run`` passes on, as DVC spells them."""

    DRY = "--dry"
    FORCE = "--force"
    SINGLE_ITEM = "--single-item"
    KEEP_GOING = "--keep-going"


def pipeline_stages(working_dir: Path) -> StagesByFile:
    """The stages of every rendered ``dvc.yaml`` of the checkout holding ``working_dir``.

    Raises:
        CheckoutNotFoundError: ``working_dir`` is in no git checkout.
        InvalidDvcFileError: A ``dvc.yaml`` cannot be read.
    """
    return read_dvc_files(working_checkout_root(working_dir).path)


def repro(address: str, flags: tuple[ReproFlag, ...], working_dir: Path) -> int:
    """Run ``dvc repro`` on what ``address`` selects and return DVC's exit code.

    Raises:
        StalePipelineError: The rendered pipeline is out of date.
        DvcNotInstalledError: This environment has no DVC.
        Every error of `check_rendered_checkout`, `pipeline_stages` and `run_targets`.
    """
    diff = check_rendered_checkout(working_dir)
    if not diff.is_clean:
        raise StalePipelineError(diff)
    targets = run_targets(address, pipeline_stages(working_dir))
    return run_dvc(
        (
            _REPRO,
            _NO_RESTORED_RUNS,
            *flags,
            _GLOB_TARGETS,
            *(target.dvc_target() for target in targets),
        ),
        working_checkout_root(working_dir).path,
    )
