"""The work of a compare stage: read the unit, run its method into the method's result directory."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.assignments.compare_method import run_compare_unit
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case import parse_compare_unit
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit, require_subject_unit
from neuralls.platform.reporting.result_envelope import result_location
from neuralls.platform.storage.trained_model import TrainedModels


def run(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Run the method the unit at ``unit`` names; return its result directory.

    The method's own failure is its ``[failed]`` outcome, not an error.

    Raises:
        InvalidUnitError: ``unit`` is no unit naming an experiment and a method.
        NoComparisonsError: ``unit`` plans no system.
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        Every error of `run_compare_unit`.
    """
    file = read_unit(unit)
    scope = require_subject_unit(unit, file)
    checkout = find_checkout_root(unit).path
    case = parse_compare_unit(file.config, ConfigContext.for_file(unit, settings))
    result_dir = checkout.joinpath(*result_location(scope.key, COMPARE, scope.subject).parts)
    models = TrainedModels(scope.key, settings.output_dir, checkout)
    run_compare_unit(case, unit, settings, models=models, result_dir=result_dir)
    return (result_dir,)
