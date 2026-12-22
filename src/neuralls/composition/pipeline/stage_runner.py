"""``neuralls stage <unit>``: run one unit by the kind its directory names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import assert_never

from neuralls.composition.pipeline.dataset_stage import run_dataset_unit
from neuralls.composition.pipeline.family_stage import run_family_unit
from neuralls.composition.pipeline.layout import UnitKind, unit_kind_of
from neuralls.composition.pipeline.machine import StageMachine, enter_stage_machine
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings


@dataclass(frozen=True, slots=True)
class StageRun:
    """What one stage ran on and wrote.

    Attributes:
        machine: The checked machine, its thread count applied.
        written: The files or directories the stage wrote.
    """

    machine: StageMachine
    written: tuple[Path, ...]


def run_unit(unit: Path, settings: NeurallsSettings) -> StageRun:
    """Run the unit at ``unit`` in this process, on its machine's roots and threads.

    Raises:
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        UnitPathError: ``unit`` is not in a kind directory under ``pipeline/units``.
        Every error of `enter_stage_machine`: the machine vars file is missing, malformed or
            names other roots than the profile.
    """
    checkout = find_checkout_root(unit)
    location = RepoPath(PurePosixPath(unit.resolve().relative_to(checkout.path).as_posix()))
    kind = unit_kind_of(location)
    machine = enter_stage_machine(checkout, settings)
    match kind:
        case UnitKind.FAMILY:
            return StageRun(machine, run_family_unit(unit, settings))
        case UnitKind.DATASET:
            return StageRun(machine, run_dataset_unit(unit, settings))
        case unreachable:
            assert_never(unreachable)
