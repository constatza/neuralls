"""Runs a case config on disk with the functions its stages run, no pipeline rendered.

Each helper narrows the case in memory to the units the render would write and hands them to the
work of their stages, so a test needs no ``dvc.yaml``, machine file or unit files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.assignments.compare_method import run_compare_unit
from neuralls.composition.assignments.compare_units import compare_units
from neuralls.composition.assignments.comparison_report import run_report_unit
from neuralls.composition.assignments.report_inputs import ReportTarget
from neuralls.composition.assignments.train_units import train_units
from neuralls.composition.assignments.training_batch import TrainingOutcome, train_unit
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.generation.process_data import generate_dataset
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.loaders.case_file import load_case_config
from neuralls.platform.config.loaders.dataset import load_data_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import report_unit
from neuralls.platform.reporting.method_outcome import MethodOutcome
from neuralls.platform.reporting.result_envelope import result_location
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import PreconditionerName


@dataclass(frozen=True, slots=True)
class ComparedMethod:
    """One compare unit that ran: its method, result directory and recorded outcome."""

    name: PreconditionerName
    directory: Path
    outcome: MethodOutcome


def _models(case: CaseConfigPath, settings: NeurallsSettings) -> TrainedModels:
    return TrainedModels(case.key, settings.output_dir, find_checkout_root(case.path).path)


def generate_from_file(
    config: Path, settings: NeurallsSettings, timings: GenerationTimingStore
) -> Path:
    """Generate the dataset of the dataset config at ``config``; return its directory."""
    return generate_dataset(load_data_config(DatasetFile(config), settings), settings, timings)


def train_case(case: CaseConfigPath, settings: NeurallsSettings) -> tuple[TrainingOutcome, ...]:
    """Train every train unit of the case, in case order."""
    config = load_case_config(case.path, settings)
    return tuple(
        train_unit(unit, case.path, settings, _models(case, settings))
        for unit in train_units(config, case.config_dir, settings)
    )


def compare_case(case: CaseConfigPath, settings: NeurallsSettings) -> tuple[ComparedMethod, ...]:
    """Run every compare unit of the case into its result directory, in case order."""
    config = load_case_config(case.path, settings)
    checkout = find_checkout_root(case.path).path
    compared = []
    for unit in compare_units(case.key, config, case.config_dir, settings):
        directory = checkout.joinpath(*result_location(case.key, COMPARE, unit.name).parts)
        outcome = run_compare_unit(
            unit.case,
            case.path,
            settings,
            models=_models(case, settings),
            result_dir=directory,
        )
        compared.append(ComparedMethod(unit.name, directory, outcome))
    return tuple(compared)


def report_case(case: CaseConfigPath, settings: NeurallsSettings) -> Path:
    """Write the case's report from its result directories; return the report directory."""
    return run_report_unit(
        report_unit(load_case_config(case.path, settings)),
        case.config_dir,
        settings,
        checkout=find_checkout_root(case.path),
        target=ReportTarget(case.key),
    )
