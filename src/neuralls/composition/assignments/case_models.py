"""The trained models of a case's assignments, as compare and the report look them up.

A checkpoint ref binds a trained model only through its ``assignment``: the model that
assignment's ``train-*`` stage writes (`TrainedModels`), trained on the assignment's dataset.
The lookup reads no file but the dataset config naming that dataset's directory, so a render
can declare a method's model inputs from it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from neuralls.composition.comparison.config_assembler import dataset_directory
from neuralls.composition.comparison.method_data_origin import TrainedModel, TrainedModelLookup
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import UnknownAssignmentError
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import AssignmentId

TRAIN_STAGE_PREFIX: Final = "train"
"""First word of every train stage's name: ``train-<case>-<config>-<assignment>``."""


def train_stage_name(key: CaseConfigKey, assignment: AssignmentId) -> StageName:
    """The pipeline stage that trains ``assignment`` of the case config ``key``."""
    return StageName.sanitize(f"{TRAIN_STAGE_PREFIX}-{key.case}-{key.config}-{assignment}")


def trained_model(
    models: TrainedModels, assignment: AssignmentId, dataset_dir: Path
) -> TrainedModel:
    """The model of ``assignment`` among ``models``, trained on the dataset at ``dataset_dir``."""
    return TrainedModel(
        assignment=assignment,
        files=models.files(assignment),
        dataset_dir=dataset_dir,
        train_stage=train_stage_name(models.key, assignment),
    )


def case_trained_models(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings, models: TrainedModels
) -> TrainedModelLookup:
    """Look up the trained model of an assignment of ``case``.

    Args:
        case: The case config, or a unit narrowed from it.
        config_dir: Directory the case's registry paths resolve relative to.
        settings: The roots its dataset configs are loaded with.
        models: Where the case config's trained models lie.

    The lookup raises `UnknownAssignmentError` for an assignment ``case`` does not declare.
    """
    entries = {AssignmentId(entry.id): entry for entry in case.assignments}

    def trained(assignment: AssignmentId) -> TrainedModel:
        entry = entries.get(assignment)
        if entry is None:
            raise UnknownAssignmentError(assignment, tuple(entries))
        binding = resolve_assignment_binding(case, config_dir, entry)
        return trained_model(models, assignment, dataset_directory(binding.data_source, settings))

    return trained
