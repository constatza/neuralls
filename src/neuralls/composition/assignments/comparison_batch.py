"""Run a whole case from its config: each compare unit in turn, or its report.

`neuralls compare` and `neuralls report` narrow the case in memory and run what the ``compare-*``
and ``report`` stages run on their units. No stage imports this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.compare_method import run_compare_unit
from neuralls.composition.assignments.compare_units import NoComparisonsError, compare_units
from neuralls.composition.assignments.comparison_report import run_report_unit
from neuralls.composition.assignments.report_inputs import ReportTarget
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import report_unit
from neuralls.platform.reporting.method_outcome import (
    MethodCompleted,
    MethodFailed,
    MethodOutcome,
)
from neuralls.platform.reporting.result_envelope import result_location
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import PreconditionerName

__all__ = [
    "ComparedMethod",
    "MethodCompleted",
    "MethodFailed",
    "result_directory",
    "run_case_report",
    "run_comparison_batch",
]
"""`MethodCompleted` and `MethodFailed` are what a compared method's outcome is."""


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


def run_case_report(case_config_path: CaseConfigPath, settings: NeurallsSettings) -> Path:
    """Load a case config from disk and write its report; return the report directory.

    The case is narrowed to its report unit in memory, so the report reads exactly what the
    ``report`` stage of the rendered pipeline reads.

    Raises:
        NoComparisonsError: The case plans no system.
        CheckoutNotFoundError: The case config is in no git checkout.
        Every error of `run_report_unit`.
    """
    case, _ = load_validated_case_config(case_config_path.path, settings)
    if not case.comparisons and not case.comparison_sweeps:
        raise NoComparisonsError
    path = case_config_path.path
    return run_report_unit(
        report_unit(case),
        case_config_path.config_dir,
        settings,
        checkout=find_checkout_root(path),
        target=ReportTarget(case_config_path.key),
    )
