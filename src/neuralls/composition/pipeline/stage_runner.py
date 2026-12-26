"""``neuralls stage <unit>``: run one unit by the operation it names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.pipeline.machine import StageMachine
from neuralls.composition.pipeline.operations.registry import KINDS
from neuralls.composition.pipeline.stage_start import start_stage
from neuralls.domain.pipeline.operation import OperationName
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit


class UnknownOperationError(ValueError):
    """A unit naming an operation neuralls does not have.

    Attributes:
        path: The unit file.
        operation: The operation it names.
    """

    def __init__(self, path: Path, operation: OperationName) -> None:
        known = ", ".join(sorted(name.value for name in KINDS))
        super().__init__(
            f"'{path}' names the operation {operation.value!r}; the operations are {known}."
        )
        self.path = path
        self.operation = operation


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
        InvalidUnitError: ``unit`` is no unit file.
        UnknownOperationError: It names an operation neuralls does not have.
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        Every error of `start_stage`: a dlkit job patch variable is set, an installed runtime
            package differs from its pin, or the machine vars file is missing, malformed, names
            other roots than the profile or describes another machine.
        Every error of the operation's work.
    """
    name = read_unit(unit).operation
    operation = KINDS.get(name)
    if operation is None:
        raise UnknownOperationError(unit, name)
    machine = start_stage(find_checkout_root(unit), settings)
    return StageRun(machine, operation.work(unit, settings))
