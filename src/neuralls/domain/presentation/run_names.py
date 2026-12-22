"""What an MLflow run is named after, as typed values; text is rendered at the tracking sink.

A run name carries the presentation objects that identify the run (a title, a method, a
dataset) plus the small typed pieces that keep sibling runs apart (a timestamp, the matrix
and right-hand-side draw of one system). It never carries an identifier or a rendered
string, so no caller can name a run after a registry id.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, assert_never

from neuralls.domain.presentation.methods import (
    DatasetQualifiedMethodPresentation,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.titles import (
    EditorialPresentation,
)
from neuralls.shared.runtime_environment import (
    CheckoutRevision,
    CleanRevision,
    DirtyRevision,
    Unreported,
    encode_revision,
)
from neuralls.shared.scientific_description.policy import NotationPolicy


@dataclass(frozen=True, slots=True)
class RunTimestamp:
    """The wall-clock stamp that tells repeated runs of the same case apart."""

    text: str

    def __post_init__(self) -> None:
        """Reject a blank, untrimmed, or multi-line stamp."""
        if not self.text or self.text != self.text.strip() or not self.text.isprintable():
            raise ValueError("RunTimestamp must be one non-blank printable line")


@dataclass(frozen=True, slots=True)
class Untimed:
    """The run sits under a session run that already carries the timestamp."""


type RunStamp = RunTimestamp | Untimed


@dataclass(frozen=True, slots=True)
class EditorialTrainingSubject:
    """A trained model named by an explicit editorial title, on the dataset it trained on."""

    editorial: EditorialPresentation
    dataset: DatasetPresentation


type TrainingSubject = DatasetQualifiedMethodPresentation | EditorialTrainingSubject
"""What a training or evaluation run is about: a dataset-trained method, or an editorial name."""


def training_dataset(subject: TrainingSubject) -> DatasetPresentation:
    """The dataset a training subject was trained on."""
    match subject:
        case DatasetQualifiedMethodPresentation(dataset=dataset):
            return dataset
        case EditorialTrainingSubject(dataset=dataset):
            return dataset
        case _:
            assert_never(subject)


@dataclass(frozen=True, slots=True)
class TrainingPresentation:
    """What a training or evaluation run is about, and the notation it is rendered with."""

    subject: TrainingSubject
    notation: NotationPolicy


type SessionPhase = Literal[
    "session_training", "session_evaluation", "session_comparison", "report"
]
"""The ``phase`` tag of a session root run; lookups filter on these exact values."""

COMPARISON_SESSION_PHASE: Final[SessionPhase] = "session_comparison"
"""The phase of a published compare session's root."""
REPORT_PHASE: Final[SessionPhase] = "report"
"""The phase of a published report's root, a child of the compare session it renders."""

type SessionStage = Literal["train", "eval", "compare", "report"]
"""The short stage word a session root run is named by."""


def session_stage(phase: SessionPhase) -> SessionStage:
    """The stage word of a session phase."""
    match phase:
        case "session_training":
            return "train"
        case "session_evaluation":
            return "eval"
        case "session_comparison":
            return "compare"
        case "report":
            return "report"
        case _:
            assert_never(phase)


@dataclass(frozen=True, slots=True)
class OneRevision:
    """Every method of a session ran at one code revision."""

    revision: CheckoutRevision


@dataclass(frozen=True, slots=True)
class MixedRevisions:
    """The methods of a session ran at more than one code revision.

    Attributes:
        revisions: Each distinct revision, sorted; an unreported one is among them as
            `Unreported`.
    """

    revisions: tuple[CheckoutRevision | Unreported, ...]

    def __post_init__(self) -> None:
        """Require at least two distinct revisions, sorted."""
        if len(set(self.revisions)) < 2 or list(self.revisions) != sorted(
            set(self.revisions), key=encode_revision
        ):
            raise ValueError(
                f"mixed revisions are two or more, distinct and sorted: {self.revisions}"
            )


type SessionRevision = OneRevision | MixedRevisions | Unreported
"""The code revision a session ran at: one, several, or not reported."""


def session_revision(revisions: Iterable[CheckoutRevision | Unreported]) -> SessionRevision:
    """The revision of a session whose methods ran at ``revisions``.

    Raises:
        ValueError: ``revisions`` is empty.
    """
    distinct = sorted(set(revisions), key=encode_revision)
    match distinct:
        case []:
            raise ValueError("a session runs at least one revision")
        case [Unreported() as unreported]:
            return unreported
        case [CleanRevision() | DirtyRevision() as revision]:
            return OneRevision(revision)
        case _:
            return MixedRevisions(tuple(distinct))


@dataclass(frozen=True, slots=True)
class SessionRunName:
    """A session root run: its stage, when it started and the code revision it ran.

    The scientific title is not part of the name: sessions of one config share an
    experiment, so stage, start time and revision are what tell them apart.
    """

    stage: SessionStage
    started: datetime
    revision: SessionRevision


@dataclass(frozen=True, slots=True)
class TrainingRunName:
    """One training run: what was trained and, for a standalone run, when."""

    subject: TrainingSubject
    stamp: RunStamp


@dataclass(frozen=True, slots=True)
class EvaluationRunName:
    """One evaluation run: the evaluated model and the dataset it is evaluated on."""

    subject: TrainingSubject


type RunName = SessionRunName | TrainingRunName | EvaluationRunName


@dataclass(frozen=True, slots=True)
class NamedRun:
    """A run name together with the case's notation; the tracking sink renders it."""

    name: RunName
    notation: NotationPolicy
