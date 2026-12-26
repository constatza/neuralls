"""Run compare unit: one method, its result written to files, no tracking store touched.

A compare unit is a case narrowed to one method (`compare_units`). Running it plans and
prepares its systems, executes the method once over them and writes the method's result
directory (`FileBenchmarkMethodSink`). The ``compare-*`` stages and `neuralls compare` both run
`run_compare_unit`.

A failure of the method itself, while it executes, is its result: ``outcome.toml`` holds
``[failed]`` and the run returns normally. Any other error (a config that does not load, a
dataset not generated or generated again meanwhile, a result that cannot be written) raises and
leaves no outcome.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from neuralls.composition.assignments.compare_inputs import (
    compare_inputs,
    method_sources,
    require_compare_inputs,
    trained_models,
)
from neuralls.composition.assignments.compare_units import NoComparisonsError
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
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.method_outcome import (
    MethodOutcome,
    method_outcome_of,
)
from neuralls.platform.reporting.result_directory import (
    FileBenchmarkMethodSink,
    FileWorkflowFailureSink,
)
from neuralls.platform.reporting.result_envelope import MeasuredAt, read_outcome
from neuralls.platform.storage.dataset_hold import hold_datasets
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.platform.tracking.runtime_environment import collect_runtime_environment
from neuralls.shared.device import resolve_device, warm_up_device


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
