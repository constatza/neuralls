"""The train units of a case: one per assignment dlkit trains, each the case narrowed to it.

A POD recipe assignment has no train unit: the comparison fits its basis, dlkit never runs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.assignments.job_loader import is_pod_recipe
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.registry import list_assignment_bindings
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import narrow_to_assignment
from neuralls.shared.types import AssignmentId


@dataclass(frozen=True, slots=True)
class TrainUnit:
    """One ``train-*`` stage's unit: a case narrowed to the assignment it trains.

    Attributes:
        assignment: The assignment.
        case: The case narrowed to it (`narrow_to_assignment`).
    """

    assignment: AssignmentId
    case: CaseConfig


def trained_assignments(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[AssignmentId, ...]:
    """The assignments dlkit trains, in case order: every one whose job is no POD recipe.

    Args:
        case: The case config.
        config_dir: Directory the case's registry paths resolve relative to.
        settings: The roots its job configs are loaded with.
    """
    return tuple(
        AssignmentId(binding.assignment_id)
        for binding in list_assignment_bindings(case, config_dir)
        if not is_pod_recipe(binding.job_config_path, settings)
    )


def train_units(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[TrainUnit, ...]:
    """The train unit of each of `trained_assignments`, in case order."""
    return tuple(
        TrainUnit(assignment, narrow_to_assignment(case, assignment))
        for assignment in trained_assignments(case, config_dir, settings)
    )
