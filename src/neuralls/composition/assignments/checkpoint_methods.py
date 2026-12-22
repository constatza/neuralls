"""The compare methods compare can build: none may load a trained checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.job_loader import is_pod_recipe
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
