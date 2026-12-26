"""Run compare units: one method each, its result written to files, no tracking store touched.

A compare unit is a case narrowed to one method (`compare_units`). Running it plans and
prepares its systems, executes the method once over them and writes the method's result
directory (`FileBenchmarkMethodSink`). `neuralls stage` runs one unit, `neuralls compare` every
unit of a case in turn; both run `run_compare_unit`.

A failure of the method itself, while it executes, is its result: ``outcome.toml`` holds
``[failed]`` and the run returns normally. Any other error (a config that does not load, a
dataset not generated or generated again meanwhile, a result that cannot be written) raises and
leaves no outcome.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.compare_inputs import (
    compare_inputs,
    method_sources,
    require_compare_inputs,
    trained_models,
)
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
from neuralls.composition.comparison.trained_methods import require_current_models
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.method_outcome import (
    MethodCompleted,
    MethodFailed,
    MethodOutcome,
    method_outcome_of,
)
from neuralls.platform.reporting.result_directory import (
    FileBenchmarkMethodSink,
    FileWorkflowFailureSink,
)
from neuralls.platform.reporting.result_envelope import MeasuredAt, read_outcome, result_location
from neuralls.platform.storage.dataset_hold import hold_datasets
from neuralls.platform.storage.trained_model import TrainedModels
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
    """Where a case's method writes: its `result_location` in ``checkout``."""
    location = result_location(case_config_path.key, COMPARE, method)
    return checkout.path.joinpath(*location.parts)


def run_compare_unit(
    unit: CaseConfig,
    unit_path: Path,
    settings: NeurallsSettings,
    *,
    models: TrainedModels,
    result_dir: Path,
) -> MethodOutcome:
    """Run the one method of ``unit`` and write its result directory ``result_dir``.

    Every input the unit reads must exist, and every trained model it loads must be current:
    its fit record of the dataset, its data and its split as they are, its checkpoint the one the record
    names, with its copy in the checkpoint archive, which is what the method loads. All are
    checked before anything runs, so a missing or replaced checkpoint is an
    error, never the method's own setup failure. So are the systems the unit plans and the rank
    of a POD method. An error up to there leaves ``result_dir`` as it was; it is then emptied, so it never
    mixes two runs. The datasets the method solves and fits on are held from before these checks
    until its outcome is written, and the result keeps their contents' digests from then. The
    method's own failure is recorded as its ``[failed]`` outcome and returned.

    Args:
        unit: The compare unit: a case narrowed to one method.
        unit_path: Where the unit, or the case it was narrowed from, lives; its directory
            anchors the unit's registry paths. It is not read here.
        settings: Runtime settings.
        models: Where the trained models of the unit's case config lie.
        result_dir: The method's result directory.

    Returns:
        The outcome ``result_dir`` records.

    Raises:
        NoComparisonsError: The unit plans no system.
        MissingCompareInputsError: An input the unit reads does not exist.
        Every error of `hold_datasets`: another process is generating a dataset, or its last
            generation did not finish. ``result_dir`` is untouched.
        MatrixSelectionError: A sweep selects more matrices than are held out, or none.
        PODRankAboveFitRowsError: A POD rank exceeds the rows its fit reads.
        DatasetChangedError: A dataset was generated again while the method ran.
        InvalidFitRecordError: A trained model's fit record is malformed.
        StaleFitRecordError: A trained model the method loads is not of its dataset
            as it is now, its checkpoint is not the one its fit record names, or that one is
            not archived.
        ArchiveRootUnsetError: The method loads a trained model and the checkpoint archive
            root is unset.
        UnitMethodCountError: The unit's systems solve with other than exactly one method.
    """
    if not unit.comparisons and not unit.comparison_sweeps:
        raise NoComparisonsError
    config_dir = unit_path.resolve().parent
    inputs = compare_inputs(unit, config_dir, settings, models)
    require_compare_inputs(inputs)
    with hold_datasets(inputs.dataset_dirs) as hold:
        require_current_models(
            trained_models(method_sources(unit, config_dir, settings, models)), settings
        )
        batch = prepare_comparison_batch(unit, unit_path, settings, models)
        device = resolve_device()
        fit_device = batch_fit_device(batch, solver_device=device)
        warm_up_device(device)
        if fit_device != device:
            warm_up_device(fit_device)
        if result_dir.exists():
            shutil.rmtree(result_dir)
        sinks = MethodSinks(
            results=FileBenchmarkMethodSink(
                result_dir,
                batch_dataset_presentations(batch.items),
                batch_solver_timing_contexts(batch.items),
                collect_runtime_environment(device),
                MeasuredAt(datetime.now(UTC)),
                hold.versions(),
            ),
            failures=FileWorkflowFailureSink(result_dir, hold.versions()),
        )
        try:
            execute_unit(batch, sinks=sinks, hold=hold, device=device, fit_device=fit_device)
        except MethodExecutionFailed as failure:
            logger.opt(exception=failure.__cause__).error("{}", failure)
    return method_outcome_of(read_outcome(result_dir))


def run_comparison_batch(
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
) -> tuple[ComparedMethod, ...]:
    """Load the case config from disk and run its compare units, one after another.

    Each method writes its `result_directory` of the checkout holding the case
    config, in method order; a method loading a trained model reads it where the case config's
    ``train-*`` stages write it. A case with two methods of one name is refused before any
    method runs.

    Raises:
        NoComparisonsError: The case plans no system.
        CheckoutNotFoundError: The case config is in no git checkout.
        DuplicateMethodNameError: Two methods share a result identifier.
    """
    master_cfg, _ = load_validated_case_config(case_config_path.path, settings)
    if not master_cfg.comparisons and not master_cfg.comparison_sweeps:
        raise NoComparisonsError
    checkout = find_checkout_root(case_config_path.path)
    units = compare_units(master_cfg, case_config_path.config_dir, settings)
    models = TrainedModels(case_config_path.key, settings.output_dir, checkout.path)
    compared: list[ComparedMethod] = []
    for unit in units:
        directory = result_directory(checkout, case_config_path, unit.name)
        outcome = run_compare_unit(
            unit.case,
            case_config_path.path,
            settings,
            models=models,
            result_dir=directory,
        )
        compared.append(ComparedMethod(unit.name, directory, outcome))
    return tuple(compared)
