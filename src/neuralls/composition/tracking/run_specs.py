"""Pure builders for MLflow run specs and structured tag dataclasses.

Every run name is a typed ``RunName`` paired with the case's notation (a ``NamedRun``);
the platform tracking adapter renders it when the run opens. Tags keep machine ids in
``*_id`` fields and rendered text in ``*_label`` fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

from neuralls.domain.presentation.methods import DatasetQualifiedMethodPresentation
from neuralls.domain.presentation.run_names import (
    EvaluationRunName,
    NamedRun,
    RunStamp,
    RunTimestamp,
    SessionPhase,
    SessionRunName,
    TrainingPresentation,
    TrainingRunName,
    Untimed,
    session_revision,
    session_stage,
)
from neuralls.domain.presentation.titles import (
    SessionTitle,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.tracking.mlflow import MlflowRunConfig
from neuralls.platform.tracking.run_names import (
    render_dataset_label,
    render_session_title,
    render_training_subject,
)
from neuralls.platform.tracking.run_writer import RUN_DESCRIPTION_TAG
from neuralls.shared.constants import PROJECT_NAME, PROJECT_TAG
from neuralls.shared.runtime_environment import CheckoutRevision, Unreported
from neuralls.shared.scientific_description.policy import NotationPolicy


def iso_timestamp(dt: datetime | None = None) -> str:
    """Return local ISO 8601 timestamp at second precision (injectable for tests).

    Args:
        dt: Optional datetime to format. Defaults to now().

    Returns:
        ISO 8601 formatted timestamp string at second precision.
    """
    return (dt or datetime.now()).strftime("%Y-%m-%dT%H:%M:%S")


def format_run_timestamp(dt: datetime | None = None) -> str:
    """Return a readable local timestamp for MLflow run names."""
    return (dt or datetime.now()).strftime("%a %d %b %Y - %H:%M:%S")


def _stamp(timestamp: str | None, *, include_timestamp: bool) -> RunStamp:
    """The run's stamp: its timestamp, or none when a session parent already carries one."""
    if not include_timestamp:
        return Untimed()
    return RunTimestamp(timestamp or format_run_timestamp())


def training_run_name(
    presentation: TrainingPresentation,
    *,
    timestamp: str | None = None,
    include_timestamp: bool = True,
) -> NamedRun:
    """The typed name of a training run: what it trains, plus a stamp when it runs standalone."""
    stamp = _stamp(timestamp, include_timestamp=include_timestamp)
    return NamedRun(TrainingRunName(presentation.subject, stamp), presentation.notation)


@dataclass(frozen=True, slots=True)
class TrainingRunTags:
    """Structured tags for a training run.

    ``subject`` is what was trained; its rendered text becomes the ``assignment_label`` tag
    and the dataset it trained on becomes the ``dataset`` tag. ``dataset_id`` stays the
    machine id so runs remain filterable by it.
    """

    phase: Literal["training"]
    assignment_id: str
    dataset_id: str
    job_id: str
    subject: DatasetQualifiedMethodPresentation
    notation: NotationPolicy

    def as_mlflow_tags(self) -> dict[str, str]:
        """Serialize to MLflow-compatible string tag dict."""
        return {
            "phase": self.phase,
            "assignment_id": self.assignment_id,
            "dataset_id": self.dataset_id,
            "dataset": render_dataset_label(self.subject.dataset, self.notation),
            "job_id": self.job_id,
            "assignment_label": render_training_subject(self.subject, self.notation),
        }


@dataclass(frozen=True, slots=True)
class EvaluationRunTags:
    """Structured tags for an eval-only run."""

    phase: Literal["evaluation"]
    assignment_id: str
    checkpoint: str
    split_file: str
    subject: DatasetQualifiedMethodPresentation
    notation: NotationPolicy

    def as_mlflow_tags(self) -> dict[str, str]:
        """Serialize to MLflow-compatible string tag dict."""
        return {
            "phase": self.phase,
            "assignment_id": self.assignment_id,
            "checkpoint": self.checkpoint,
            "split_file": self.split_file,
            "dataset": render_dataset_label(self.subject.dataset, self.notation),
            "assignment_label": render_training_subject(self.subject, self.notation),
        }


@dataclass(frozen=True, slots=True)
class SessionRunTags:
    """Structured tags for a session root run (training, evaluation or comparison).

    Attributes:
        phase: The session phase lookups filter on; its stage word is the ``neuralls.stage`` tag.
        case_config_path: Full path string.
        started_at: ISO timestamp (local).
        config: The case config, rendered as the ``neuralls.config`` tag.
        title: What the session ran on; rendered as the ``title`` tag and the run description.
        notation: The case notation the title is rendered with.
    """

    phase: SessionPhase
    case_config_path: str
    started_at: str
    config: CaseConfigKey
    title: SessionTitle
    notation: NotationPolicy

    def as_mlflow_tags(self) -> dict[str, str]:
        """Serialize to MLflow-compatible string tag dict."""
        return {
            **root_run_tags(self.phase, self.config),
            **title_tags(render_session_title(self.title, self.notation)),
            "case_config_path": self.case_config_path,
            STARTED_AT_TAG: self.started_at,
        }


STARTED_AT_TAG: Final = "started_at"
"""Root-run tag holding when the session started, local ISO time."""

CONFIG_TAG = "neuralls.config"
"""Root-run tag holding the case config key, ``<case>/<config>``."""

TITLE_TAG = "title"
"""Root-run tag holding the rendered scientific title."""


def root_run_tags(phase: SessionPhase, config: CaseConfigKey) -> dict[str, str]:
    """The tags every root run carries: its lookup phase, config key, stage word and project."""
    return {
        "phase": phase,
        CONFIG_TAG: str(config),
        "neuralls.stage": session_stage(phase),
        PROJECT_TAG: PROJECT_NAME,
    }


def title_tags(title: str) -> dict[str, str]:
    """A root run's rendered title, as its ``title`` tag and its MLflow description."""
    return {TITLE_TAG: title, RUN_DESCRIPTION_TAG: title}


def build_training_run_spec(
    *,
    assignment_id: str,
    dataset_id: str,
    job_id: str,
    presentation: TrainingPresentation,
    experiment_name: str,
    workspace_root: Path,
    timestamp: str | None = None,
    include_timestamp: bool = True,
) -> MlflowRunConfig:
    """Build complete MlflowRunConfig for a training run.

    The run is named by what it trains (``subject``) plus a timestamp when it runs
    standalone; batch runs omit the timestamp because the session parent carries it.
    """
    tags = TrainingRunTags(
        phase="training",
        assignment_id=assignment_id,
        dataset_id=dataset_id,
        job_id=job_id,
        subject=presentation.subject,
        notation=presentation.notation,
    )
    return MlflowRunConfig(
        experiment_name=experiment_name,
        name=training_run_name(
            presentation, timestamp=timestamp, include_timestamp=include_timestamp
        ),
        tags=tags.as_mlflow_tags(),
        workspace_root=workspace_root,
    )


def build_session_run_spec(
    *,
    title: SessionTitle,
    notation: NotationPolicy,
    case_config_path: Path,
    config: CaseConfigKey,
    phase: SessionPhase,
    revision: CheckoutRevision | Unreported,
    started: datetime | None = None,
) -> tuple[NamedRun, SessionRunTags]:
    """Build (run, SessionRunTags) for one session root run.

    Shared by training, evaluation and comparison batches: the root is named by its stage,
    start time and code revision; what it ran on is its ``title`` tag and description.
    """
    started = started or datetime.now()
    run = NamedRun(
        SessionRunName(session_stage(phase), started, session_revision((revision,))), notation
    )
    tags = SessionRunTags(
        phase=phase,
        case_config_path=case_config_path.as_posix(),
        started_at=iso_timestamp(started),
        config=config,
        title=title,
        notation=notation,
    )
    return run, tags


def build_evaluation_run(presentation: TrainingPresentation) -> NamedRun:
    """The typed name of a checkpoint evaluation run."""
    return NamedRun(EvaluationRunName(presentation.subject), presentation.notation)


def build_evaluation_tags(
    *,
    assignment_id: str,
    presentation: TrainingPresentation,
    checkpoint: Path,
    split_file: Path,
) -> EvaluationRunTags:
    """Build structured tags for a checkpoint evaluation run: the files it evaluated."""
    return EvaluationRunTags(
        phase="evaluation",
        assignment_id=assignment_id,
        checkpoint=str(checkpoint),
        split_file=str(split_file),
        subject=presentation.subject,
        notation=presentation.notation,
    )
