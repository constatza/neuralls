"""``neuralls stage <unit>``: run one unit by the kind its directory names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from neuralls.composition.pipeline.compare_stage import run_compare_unit_file
from neuralls.composition.pipeline.dataset_stage import run_dataset_unit
from neuralls.composition.pipeline.family_stage import run_family_unit
from neuralls.composition.pipeline.layout import UnitKind, unit_kind_of
from neuralls.composition.pipeline.machine import StageMachine
from neuralls.composition.pipeline.report_stage import run_report_unit_file
from neuralls.composition.pipeline.stage_start import start_stage
from neuralls.composition.pipeline.train_stage import run_train_unit_file
from neuralls.domain.pipeline.paths import repo_path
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
        Every error of `start_stage`: a dlkit job patch variable is set, an installed runtime
            package differs from its pin, or the machine vars file is missing, malformed, names
            other roots than the profile or describes another machine.
        Every error of the kind's runner.
    """
    checkout = find_checkout_root(unit)
    kind = unit_kind_of(repo_path(unit.resolve(), checkout.path))
    machine = start_stage(checkout, settings)
    match kind:
        case UnitKind.FAMILY:
            return StageRun(machine, run_family_unit(unit, settings))
        case UnitKind.DATASET:
            return StageRun(machine, run_dataset_unit(unit, settings))
        case UnitKind.TRAIN:
            return StageRun(machine, run_train_unit_file(unit, settings))
        case UnitKind.COMPARE:
            return StageRun(machine, run_compare_unit_file(unit, settings))
        case UnitKind.REPORT:
            return StageRun(machine, run_report_unit_file(unit, settings))
        case unreachable:
            assert_never(unreachable)
