"""The work of a train stage: read the unit, train its assignment into a checkpoint and record."""

from __future__ import annotations

from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.train_units import TrainUnit
from neuralls.composition.assignments.training_batch import (
    Trained,
    TrainingFailed,
    TrainingFailedError,
    train_unit,
)
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit, require_subject_unit
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import AssignmentId


def run(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Train the assignment the unit at ``unit`` names; return its checkpoint and fit record.

    Raises:
        InvalidUnitError: ``unit`` is no unit naming an experiment and an assignment.
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        TrainingFailedError: The assignment's training or its finalization failed.
        Every error of `train_unit`.
    """
    file = read_unit(unit)
    scope = require_subject_unit(unit, file)
    case = parse_case_config(dict(file.config), ConfigContext.for_file(unit, settings))
    models = TrainedModels(scope.key, settings.output_dir, find_checkout_root(unit).path)
    match train_unit(TrainUnit(AssignmentId(scope.subject), case), unit, settings, models):
        case Trained(files=files):
            return (files.checkpoint, files.fit_record)
        case TrainingFailed(assignment=assignment, error=error):
            raise TrainingFailedError(assignment, error)
        case unreachable:
            assert_never(unreachable)
