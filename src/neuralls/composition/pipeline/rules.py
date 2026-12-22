"""Rules a stage's config must meet before the pipeline renderer writes the stage."""

from __future__ import annotations

from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.job_loader import is_pod_recipe
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import iter_checkpoint_refs
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import (
    AssignmentMethod,
    CompareMethod,
    PreconditionerMethod,
    compare_methods,
)
from neuralls.shared.types import DatasetFormat

PIPELINE_DATASET_FORMAT: DatasetFormat = "hdf5"
"""The one storage format a pipeline dataset stage writes.

Its outs are the fixed files ``dataset.h5``, ``split.json`` and ``manifest.json``: a zarr
or npy dataset is a directory tree whose files the stage could not name in advance.
"""


class NonHdf5DatasetError(ValueError):
    """A dataset config stores its dataset in a format other than HDF5.

    Attributes:
        dataset_id: The dataset config's id.
        dataset_format: The format it names.
    """

    def __init__(self, dataset_id: str, dataset_format: DatasetFormat) -> None:
        self.dataset_id = dataset_id
        self.dataset_format = dataset_format
        super().__init__(
            f"Dataset '{dataset_id}' is stored as {dataset_format!r}; a pipeline dataset "
            f"stage writes only {PIPELINE_DATASET_FORMAT!r}. Set [output] dataset_format = "
            f"{PIPELINE_DATASET_FORMAT!r}."
        )


def require_hdf5(config: DataConfigFile) -> DataConfigFile:
    """Return ``config`` when it stores its dataset as HDF5.

    Raises:
        NonHdf5DatasetError: It names another storage format.
    """
    if config.output.dataset_format != PIPELINE_DATASET_FORMAT:
        raise NonHdf5DatasetError(config.id, config.output.dataset_format)
    return config


class CheckpointMethodError(ValueError):
    """A compare method loads a trained checkpoint, which compare cannot build.

    Compare reads no training run and resolves no model, so a method that bears a
    checkpoint ref has nothing to load its model from: a neural preconditioner, an AMG
    method with a neural coarsening or neural transfers, or the method of a ``train`` or
    ``search`` assignment.

    Attributes:
        method: The refused method.
    """

    def __init__(self, method: CompareMethod) -> None:
        self.method = method
        super().__init__(
            f"{method} loads a trained checkpoint; compare builds no method from a checkpoint. "
            "Remove it from the case's compare methods."
        )


def require_checkpoint_free_methods(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> CaseConfig:
    """Return ``case`` when none of its compare methods loads a trained checkpoint.

    Args:
        case: The case config, or a compare unit narrowed from it.
        config_dir: Directory the case's registry paths resolve relative to.
        settings: Runtime settings, to load an assignment's job.

    Raises:
        CheckpointMethodError: For the first compare method that bears a checkpoint ref.
    """
    for method in compare_methods(case):
        if _loads_checkpoint(case, method, config_dir, settings):
            raise CheckpointMethodError(method)
    return case


def _loads_checkpoint(
    case: CaseConfig, method: CompareMethod, config_dir: Path, settings: NeurallsSettings
) -> bool:
    """Whether ``method`` bears a checkpoint ref: every job kind but a POD recipe is trained."""
    match method:
        case PreconditionerMethod(name=name):
            specs = [spec for spec in case.compare.preconditioners if spec.name == name]
            return any(True for _ in iter_checkpoint_refs(specs))
        case AssignmentMethod(assignment_id=assignment_id):
            entry = next(entry for entry in case.assignments if entry.id == assignment_id)
            binding = resolve_assignment_binding(case, config_dir, entry)
            return not is_pod_recipe(binding.job_config_path, settings)
        case _ as unreachable:
            assert_never(unreachable)
