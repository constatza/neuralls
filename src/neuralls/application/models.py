"""Application-layer reporting models for assignment execution results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from neuralls.domain.presentation.run_names import TrainingPresentation


@dataclass(frozen=True, slots=True)
class TaskSucceeded:
    """A task that finished (e.g., training, prediction).

    Args:
        name: Task name.
        artifacts: Paths to produced artifacts.
        metrics: Computed metrics.
    """

    name: str
    artifacts: tuple[Path, ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TaskFailed:
    """A task that failed.

    Args:
        name: Task name.
        error: Why it failed.
    """

    name: str
    error: str


type TaskResult = TaskSucceeded | TaskFailed
"""The closed set of outcomes of a single task execution."""


@dataclass(frozen=True, slots=True)
class AssignmentSucceeded:
    """An assignment whose checkpoint and metrics live under an MLflow run.

    Args:
        assignment_id: Stable assignment identifier.
        presentation: What the assignment trains and the notation it is described with;
            every sink renders its own text from it.
        mlflow_run_id: The run holding the checkpoint and metrics.
        tasks: Individual task outcomes.
    """

    assignment_id: str
    presentation: TrainingPresentation
    mlflow_run_id: str
    tasks: tuple[TaskResult, ...] = ()


@dataclass(frozen=True, slots=True)
class AssignmentFailed:
    """An assignment that failed, before or after a run was established.

    Args:
        assignment_id: Stable assignment identifier.
        presentation: What the assignment trains and the notation it is described with;
            every sink renders its own text from it.
        error: Why it failed.
        tasks: Individual task outcomes.
    """

    assignment_id: str
    presentation: TrainingPresentation
    error: str
    tasks: tuple[TaskResult, ...] = ()


type AssignmentResult = AssignmentSucceeded | AssignmentFailed
"""The closed set of final reports for a single assignment."""
