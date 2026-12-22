"""``neuralls pipeline machine`` and the machine check every ``neuralls stage`` runs first.

``dvc.yaml`` resolves every data path through the machine vars file, while a stage writes
through the profile's roots. If the two disagreed, DVC would hash one directory while the
stage wrote another, so a stage refuses to start until they match. A timed stage declares the
file's machine facts as params, so a stage also refuses to start on a machine whose detected
facts (host, CPU, device) differ from the file's: its timings would be keyed on another machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

import torch

from neuralls.composition.pipeline.layout import MACHINE_VARS_FILE, data_root
from neuralls.domain.pipeline.machine import (
    FactMismatch,
    MachineFacts,
    MachineRoots,
    MachineVars,
    RootMismatch,
    RootSpelling,
    fact_mismatches,
    root_mismatches,
)
from neuralls.domain.pipeline.paths import DataRoot
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.machine_vars import (
    MACHINE_COMMAND,
    read_machine_vars,
    write_machine_vars,
)
from neuralls.platform.config.settings import NeurallsSettings, RootVariable
from neuralls.platform.process_threads import Pinned, ThreadPlacement, Unpinned, apply_threads
from neuralls.platform.tracking.runtime_environment import collect_machine_facts
from neuralls.shared.device import resolve_device


class UnsetRootError(ValueError):
    """The profile leaves a data root unset; every stage needs all of them.

    Attributes:
        variable: The variable that would set it.
    """

    def __init__(self, variable: RootVariable) -> None:
        super().__init__(f"{variable.value} is not set: set it in the profile or the environment.")
        self.variable = variable


class MachineRootsMismatchError(ValueError):
    """The profile's data roots differ from the machine vars file's.

    Attributes:
        mismatches: Each differing root, in `DataRoot` order.
    """

    def __init__(self, mismatches: tuple[RootMismatch, ...]) -> None:
        listed = "; ".join(
            f"{mismatch.root.value}: profile '{mismatch.profile.text}', "
            f"{MACHINE_VARS_FILE.render()} '{mismatch.machine.text}'"
            for mismatch in mismatches
        )
        super().__init__(
            f"The profile's data roots differ from {MACHINE_VARS_FILE.render()} ({listed}); "
            f"rerun `{MACHINE_COMMAND}` or switch to the profile it was written with."
        )
        self.mismatches = mismatches


class MachineDriftError(ValueError):
    """The running machine differs from the one the machine vars file describes.

    A timed stage declares the file's facts as params, so a timing taken on other hardware,
    or with no GPU where the file names one, would be recorded under the wrong machine.

    Attributes:
        mismatches: Each differing fact, in `MachineFact` order.
    """

    def __init__(self, mismatches: tuple[FactMismatch, ...]) -> None:
        listed = "; ".join(
            f"{mismatch.fact.value}: {MACHINE_VARS_FILE.render()} {mismatch.recorded!r}, "
            f"this machine {mismatch.live!r}"
            for mismatch in mismatches
        )
        super().__init__(
            f"This machine is not the one {MACHINE_VARS_FILE.render()} describes ({listed}); "
            f"rerun `{MACHINE_COMMAND}` on it."
        )
        self.mismatches = mismatches


def _spelling(settings: NeurallsSettings, variable: RootVariable) -> RootSpelling:
    """The root ``variable`` sets, spelled as the machine vars file spells it.

    Raises:
        UnsetRootError: The root is unset.
    """
    match settings.root(variable):
        case None:
            raise UnsetRootError(variable)
        case Path() as path:
            return RootSpelling.of(path)


def profile_roots(settings: NeurallsSettings) -> MachineRoots:
    """The data roots of ``settings`` as the machine vars file spells them.

    Raises:
        UnsetRootError: A root is unset.
    """
    spelled = {data_root(variable): _spelling(settings, variable) for variable in RootVariable}
    return MachineRoots(
        raw=spelled[DataRoot.RAW],
        processed=spelled[DataRoot.PROCESSED],
        output=spelled[DataRoot.OUTPUT],
        archive=spelled[DataRoot.ARCHIVE],
    )


def _vars_path(checkout: CheckoutRoot) -> Path:
    return checkout.path.joinpath(*MACHINE_VARS_FILE.path.parts)


def write_machine(
    checkout: CheckoutRoot, settings: NeurallsSettings, threads: int | None
) -> tuple[Path, MachineVars]:
    """Write this machine's roots and facts to the checkout's machine vars file.

    Args:
        checkout: The checkout.
        settings: The active profile's roots.
        threads: Threads every stage runs with; None takes torch's default for this machine.

    Returns:
        The file and what it holds.

    Raises:
        UnsetRootError: A root is unset.
        InvalidThreadCountError: ``threads`` is below one.
    """
    machine_vars = MachineVars(
        roots=profile_roots(settings),
        machine=live_machine_facts(torch.get_num_threads() if threads is None else threads),
    )
    path = _vars_path(checkout)
    write_machine_vars(path, machine_vars)
    return path, machine_vars


@dataclass(frozen=True, slots=True)
class StageMachine:
    """The machine a stage runs on, once its roots are checked and its threads applied.

    Attributes:
        facts: The machine facts the vars file holds.
        placement: Where the stage's threads run.
    """

    facts: MachineFacts
    placement: ThreadPlacement

    def describe(self) -> str:
        """One log line: the thread count and the CPUs the stage is pinned to."""
        threads = f"threads {self.facts.threads}"
        match self.placement:
            case Pinned(cpus=cpus):
                return f"{threads}, pinned to CPUs {', '.join(map(str, cpus))}"
            case Unpinned():
                return f"{threads}, not pinned (this OS has no CPU affinity call)"
            case unreachable:
                assert_never(unreachable)


def require_matching_roots(settings: NeurallsSettings, machine_vars: MachineVars) -> None:
    """Fail unless ``settings`` sets every data root as ``machine_vars`` spells it.

    Raises:
        UnsetRootError: A profile root is unset.
        MachineRootsMismatchError: A profile root differs from the file's.
    """
    mismatches = root_mismatches(profile_roots(settings), machine_vars.roots)
    if mismatches:
        raise MachineRootsMismatchError(mismatches)


def require_matching_facts(recorded: MachineFacts, live: MachineFacts) -> None:
    """Fail unless the running machine's detected facts are the vars file's.

    Raises:
        MachineDriftError: A detected fact differs.
    """
    mismatches = fact_mismatches(recorded, live)
    if mismatches:
        raise MachineDriftError(mismatches)


def live_machine_facts(threads: int) -> MachineFacts:
    """The facts of the running machine, on the device `resolve_device` picks.

    ``threads`` is the vars file's count, which a stage applies rather than detects.

    Raises:
        UnreportedMachineFactError: The platform reports no host name, CPU model or CPU count.
    """
    return collect_machine_facts(resolve_device(), threads)


def checked_machine_vars(checkout: CheckoutRoot, settings: NeurallsSettings) -> MachineVars:
    """The checkout's machine vars, once the profile's roots and this machine are checked.

    The device fact is checked against `resolve_device`, the device a compare stage solves on
    and fits a ``fit_device = "auto"`` coarse space on: once it matches, both resolve to the
    device the file names.

    Raises:
        MachineVarsMissingError: The checkout has no machine vars file.
        InvalidMachineVarsError: The file is malformed.
        UnsetRootError: A profile root is unset.
        MachineRootsMismatchError: A profile root differs from the file's.
        UnreportedMachineFactError: This machine reports no host name, CPU model or CPU count.
        MachineDriftError: This machine's detected facts differ from the file's.
    """
    machine_vars = read_machine_vars(_vars_path(checkout))
    require_matching_roots(settings, machine_vars)
    require_matching_facts(machine_vars.machine, live_machine_facts(machine_vars.machine.threads))
    return machine_vars


def enter_stage_machine(checkout: CheckoutRoot, settings: NeurallsSettings) -> StageMachine:
    """Check the profile's roots and this machine against the vars file, then apply its threads.

    Raises:
        Every error of `checked_machine_vars`.
    """
    machine_vars = checked_machine_vars(checkout, settings)
    return StageMachine(machine_vars.machine, apply_threads(machine_vars.machine.threads))
