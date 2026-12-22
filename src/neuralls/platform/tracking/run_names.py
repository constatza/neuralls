"""Render a typed run name to the plain Unicode text MLflow shows.

Composition builds run names from presentation objects; this adapter is the only place
they become text, so a run name cannot be assembled from an id or an unvalidated string.
"""

from __future__ import annotations

from dataclasses import replace
from typing import assert_never

from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    DatasetQualifiedMethodPresentation,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.render import render_dataset, render_method, render_title
from neuralls.domain.presentation.run_names import (
    EditorialTrainingSubject,
    EvaluationRunName,
    MixedRevisions,
    NamedRun,
    OneRevision,
    RunName,
    RunStamp,
    RunTimestamp,
    SessionRunName,
    TrainingPresentation,
    TrainingRunName,
    TrainingSubject,
    Untimed,
    training_dataset,
)
from neuralls.domain.presentation.titles import (
    CollectionTitle,
    ComparisonScopePresentation,
    EditorialPresentation,
    SessionTitle,
)
from neuralls.shared.runtime_environment import (
    CheckoutRevision,
    CleanRevision,
    DirtyRevision,
    Unreported,
    encode_revision,
)
from neuralls.shared.scientific_description.policy import (
    NotationPolicy,
    RenderProfile,
    RenderTarget,
)

RUN_NAME_PROFILE = RenderProfile(name="run_name", include_context=False)
"""Run names list the compact facts on one line; MLflow does not wrap them."""

_PART_SEPARATOR = " | "
_COLLECTION_SEPARATOR = "; "
_SESSION_SEPARATOR = " · "

MIXED_REVISIONS_TEXT = "mixed revisions"
"""What a session name shows in place of a revision when its methods ran at several."""
_SESSION_STARTED_FORMAT = "%Y-%m-%d %H:%M"
_REVISION_LENGTH = 8


def _stamped(text: str, stamp: RunStamp) -> str:
    match stamp:
        case RunTimestamp(text=stamped):
            return f"{text}{_PART_SEPARATOR}{stamped}"
        case Untimed():
            return text
        case _:
            assert_never(stamp)


def _plain(notation: NotationPolicy) -> NotationPolicy:
    """``notation`` rendered as plain text: MLflow names, tags and logs show no markup."""
    return replace(notation, target=RenderTarget.PLAIN)


def _title_text(title: SessionTitle, policy: NotationPolicy) -> str:
    match title:
        case CollectionTitle(parts=parts):
            return _COLLECTION_SEPARATOR.join(sorted(_title_text(part, policy) for part in parts))
        case ComparisonScopePresentation(dataset=dataset):
            return render_dataset(dataset, RUN_NAME_PROFILE, policy).text
        case EditorialPresentation():
            return render_title(title, RUN_NAME_PROFILE, policy).text
        case _:
            assert_never(title)


def _short_revision(revision: CheckoutRevision) -> str:
    """``revision`` with its commit cut to ``_REVISION_LENGTH`` characters, dirty kept."""
    match revision:
        case CleanRevision(commit=commit):
            return encode_revision(CleanRevision(commit[:_REVISION_LENGTH]))
        case DirtyRevision(commit=commit):
            return encode_revision(DirtyRevision(commit[:_REVISION_LENGTH]))
        case unreachable:
            assert_never(unreachable)


def render_session_title(title: SessionTitle, notation: NotationPolicy) -> str:
    """Render a session's scientific title as plain text, for its ``title`` tag and description."""
    return _title_text(title, _plain(notation))


def _subject_text(subject: TrainingSubject, profile: RenderProfile, policy: NotationPolicy) -> str:
    """The subject's title: a dataset-trained method, or an editorial name and its dataset."""
    match subject:
        case DatasetQualifiedMethodPresentation():
            return render_method(subject, profile, policy).text
        case EditorialTrainingSubject(editorial=editorial, dataset=dataset):
            return (
                f"{editorial.title}{_PART_SEPARATOR}{render_dataset(dataset, profile, policy).text}"
            )
        case _:
            assert_never(subject)


def render_training_subject(subject: TrainingSubject, notation: NotationPolicy) -> str:
    """Render what a training or evaluation run is about, for a ``*_label`` tag."""
    return _subject_text(subject, RUN_NAME_PROFILE, _plain(notation))


def render_dataset_label(dataset: DatasetPresentation, notation: NotationPolicy) -> str:
    """Render a dataset as plain text, for logs and summaries."""
    return render_dataset(dataset, RUN_NAME_PROFILE, _plain(notation)).text


def render_training_dataset(subject: TrainingSubject, notation: NotationPolicy) -> str:
    """Render the dataset a training subject was trained on, for a ``dataset`` tag or param."""
    return render_dataset_label(training_dataset(subject), notation)


def render_method_label(method: ConfiguredMethodPresentation, notation: NotationPolicy) -> str:
    """Render a configured method as plain text, for logs and summaries."""
    return render_method(method, RUN_NAME_PROFILE, _plain(notation)).text


def render_training_label(presentation: TrainingPresentation) -> str:
    """Render what a training presentation is about, for logs, summaries and report legends."""
    return render_training_subject(presentation.subject, presentation.notation)


def render_run_name(name: RunName, notation: NotationPolicy) -> str:
    """Render ``name`` as plain text under the case's symbol overrides."""
    policy = _plain(notation)
    profile = RUN_NAME_PROFILE
    match name:
        case SessionRunName():
            return render_session_run_name(name)
        case TrainingRunName(subject=subject, stamp=stamp):
            return _stamped(_subject_text(subject, profile, policy), stamp)
        case EvaluationRunName(subject=subject):
            return _subject_text(subject, profile, policy)
        case _:
            assert_never(name)


def render_session_run_name(name: SessionRunName) -> str:
    """Render a session root's name: its stage, start time and short revision.

    It holds no scientific text, so it needs no notation: publishing names the runs of a
    report it reads from files, where no case notation is at hand.
    """
    parts = [name.stage, name.started.strftime(_SESSION_STARTED_FORMAT)]
    match name.revision:
        case OneRevision(revision=revision):
            parts.append(_short_revision(revision))
        case MixedRevisions():
            parts.append(MIXED_REVISIONS_TEXT)
        case Unreported():
            pass
        case unreachable:
            assert_never(unreachable)
    return _SESSION_SEPARATOR.join(parts)


def run_name_text(run: NamedRun) -> str:
    """The text MLflow (or dlkit, for the runs it opens) shows for ``run``."""
    return render_run_name(run.name, run.notation)
