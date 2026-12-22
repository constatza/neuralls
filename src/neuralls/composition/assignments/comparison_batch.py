"""Run compare units: one method each, its result written to files, no tracking store touched.

A compare unit is a case narrowed to one method (`compare_units`). Running it plans and
prepares its systems, executes the method once over them and writes the method's result
directory (`FileBenchmarkMethodSink`). `neuralls stage` runs one unit, `neuralls compare` every
unit of a case in turn; both run `run_compare_unit`.

A failure of the method itself, while it executes, is its result: ``outcome.toml`` holds
``[failed]`` and the run returns normally. Any other error (a config that does not load, a
dataset not generated, a result that cannot be written) raises and leaves no outcome.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.compare_units import compare_units
from neuralls.composition.assignments.comparison_execute import (
    MethodExecutionFailed,
    MethodSinks,
    batch_dataset_presentations,
    batch_fit_device,
    batch_solver_timing_contexts,
    execute_unit,
)
from neuralls.composition.assignments.comparison_prepare import prepare_comparison_batch
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.pipeline.rules import require_checkpoint_free_methods
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.method_outcome import MethodCompleted, MethodFailed, MethodOutcome
from neuralls.platform.reporting.result_directory import (
    FileBenchmarkMethodSink,
    FileWorkflowFailureSink,
    read_outcome,
    result_location,
)
from neuralls.platform.tracking.runtime_environment import collect_runtime_environment
from neuralls.shared.device import resolve_device, warm_up_device
from neuralls.shared.types import PreconditionerName

__all__ = [
    "ComparedMethod",
    "MethodCompleted",
    "MethodFailed",
    "NoComparisonsError",
    "result_directory",
    "run_compare_unit",
    "run_comparison_batch",
    "run_loaded_comparison_batch",
]
"""`MethodCompleted` and `MethodFailed` are what a compared method's outcome is."""


class NoComparisonsError(ValueError):
    """A case or compare unit that plans no system."""

    def __init__(self) -> None:
        super().__init__(
            "Case config must define at least one [[comparisons]] or [[comparison_sweeps]] entry."
        )


@dataclass(frozen=True, slots=True)
class ComparedMethod:
    """One compare method that ran, with what its result directory records.

    Attributes:
        name: The method's result identifier.
        directory: Its result directory.
        outcome: Whether it completed or stopped at a failure.
    """

    name: PreconditionerName
    directory: Path
    outcome: MethodOutcome


def result_directory(
    checkout: CheckoutRoot, case_config_path: CaseConfigPath, method: PreconditionerName
) -> Path:
    """``<checkout>/results/<case>/<config>/<method>``: where a case's method writes."""
    location = result_location(
        case_config_path.path.parent.name, case_config_path.path.stem, method
    )
    return checkout.path.joinpath(*location.parts)


def run_compare_unit(
    unit: CaseConfig,
    unit_path: Path,
    settings: NeurallsSettings,
    *,
    result_dir: Path,
    timings: GenerationTimingStore,
) -> MethodOutcome:
    """Run the one method of ``unit`` and write its result directory ``result_dir``.

    ``result_dir`` is emptied first, so it never mixes two runs. The method's own failure is
    recorded as its ``[failed]`` outcome and returned.

    Args:
        unit: The compare unit: a case narrowed to one method.
        unit_path: Where the unit, or the case it was narrowed from, lives; its directory
            anchors the unit's registry paths. It is not read here.
        settings: Runtime settings.
        result_dir: The method's result directory.
        timings: Where each dataset's generation timing is read, for the offline cost.

    Returns:
        The outcome ``result_dir`` records.

    Raises:
        NoComparisonsError: The unit plans no system.
        CheckpointMethodError: The unit's method loads a trained checkpoint.
        UnitMethodCountError: The unit's systems solve with other than exactly one method.
    """
    if not unit.comparisons and not unit.comparison_sweeps:
        raise NoComparisonsError
    require_checkpoint_free_methods(unit, unit_path.parent, settings)
    if result_dir.exists():
        shutil.rmtree(result_dir)
    batch = prepare_comparison_batch(unit, unit_path, settings, timings)
    device = resolve_device()
    fit_device = batch_fit_device(batch, solver_device=device)
    warm_up_device(device)
    if fit_device != device:
        warm_up_device(fit_device)
    sinks = MethodSinks(
        results=FileBenchmarkMethodSink(
            result_dir,
            batch_dataset_presentations(batch.items),
            batch_solver_timing_contexts(batch.items),
            collect_runtime_environment(device),
        ),
        failures=FileWorkflowFailureSink(result_dir),
    )
    try:
        execute_unit(batch, sinks=sinks, device=device, fit_device=fit_device)
    except MethodExecutionFailed as failure:
        logger.opt(exception=failure.__cause__).error("{}", failure)
    return read_outcome(result_dir)


def run_comparison_batch(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    *,
    timings: GenerationTimingStore,
) -> tuple[ComparedMethod, ...]:
    """Load the case config from disk and run its compare units, one after another.

    The disk edge of `run_loaded_comparison_batch`.
    """
    master_cfg, _ = load_validated_case_config(case_config_path.path, settings)
    return run_loaded_comparison_batch(master_cfg, case_config_path, settings, timings=timings)


def run_loaded_comparison_batch(
    master_cfg: CaseConfig,
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    *,
    timings: GenerationTimingStore,
) -> tuple[ComparedMethod, ...]:
    """Run every compare unit of an already-loaded case config, in method order.

    Each method writes ``results/<case>/<config>/<method>`` of the checkout holding the case
    config. A case with a method that loads a trained checkpoint, or with two methods of one
    name, is refused before any method runs.

    Raises:
        NoComparisonsError: The case plans no system.
        CheckoutNotFoundError: The case config is in no git checkout.
        CheckpointMethodError: A method loads a trained checkpoint.
        DuplicateMethodNameError: Two methods share a result identifier.
    """
    if not master_cfg.comparisons and not master_cfg.comparison_sweeps:
        raise NoComparisonsError
    checkout = find_checkout_root(case_config_path.path)
    units = compare_units(master_cfg, case_config_path.config_dir, settings)
    compared: list[ComparedMethod] = []
    for unit in units:
        directory = result_directory(checkout, case_config_path, unit.name)
        outcome = run_compare_unit(
            unit.case,
            case_config_path.path,
            settings,
            result_dir=directory,
            timings=timings,
        )
        compared.append(ComparedMethod(unit.name, directory, outcome))
    return tuple(compared)
