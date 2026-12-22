"""Run names are target-specific renders of typed presentations, never ids."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import pytest

from neuralls.domain.presentation.methods import DatasetQualifiedMethodPresentation
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.run_names import (
    EditorialTrainingSubject,
    EvaluationRunName,
    MixedRevisions,
    OneRevision,
    RunName,
    RunTimestamp,
    SessionRunName,
    TrainingRunName,
    Untimed,
)
from neuralls.domain.presentation.titles import (
    ComparisonScopePresentation,
    EditorialPresentation,
    session_title,
)
from neuralls.platform.tracking.run_names import render_run_name, render_session_title
from neuralls.shared.runtime_environment import CleanRevision, DirtyRevision, Unreported
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import NotationPolicy

PLAIN = NotationPolicy.default()
STAMP = RunTimestamp("Mon 26 Oct 2026 - 10:00:00")
STARTED = datetime(2026, 11, 18, 7, 26, 41)
REVISION = "d5d807fe0123456789abcdef0123456789abcdef"


def _pod(dataset: DatasetPresentation) -> DatasetQualifiedMethodPresentation:
    return DatasetQualifiedMethodPresentation(
        ScientificDescription("POD"), dataset, dataset.generation.generated_rows
    )


def _graph_net(dataset: DatasetPresentation) -> EditorialTrainingSubject:
    return EditorialTrainingSubject(EditorialPresentation("Graph net run"), dataset)


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(
            lambda ds: TrainingRunName(_pod(ds), Untimed()),
            "POD | CG Errors (k=20, N=100)",
            id="training-trained-method",
        ),
        pytest.param(
            lambda ds: TrainingRunName(_graph_net(ds), STAMP),
            "Graph net run | Test problem | CG Errors (k=20, N=100) | Mon 26 Oct 2026 - 10:00:00",
            id="training-editorial",
        ),
    ],
)
def test_run_name_renders_its_exact_text(
    dataset_presentation: DatasetPresentation,
    build: Callable[[DatasetPresentation], RunName],
    expected: str,
) -> None:
    assert render_run_name(build(dataset_presentation), PLAIN) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param(
            SessionRunName("compare", STARTED, OneRevision(CleanRevision(REVISION))),
            "compare · 2026-11-18 07:26 · d5d807fe",
            id="compare",
        ),
        pytest.param(
            SessionRunName("train", STARTED, OneRevision(DirtyRevision(REVISION))),
            "train · 2026-11-18 07:26 · d5d807fe-dirty",
            id="train-dirty",
        ),
        pytest.param(
            SessionRunName(
                "compare",
                STARTED,
                MixedRevisions((CleanRevision(REVISION), DirtyRevision(REVISION))),
            ),
            "compare · 2026-11-18 07:26 · mixed revisions",
            id="compare-mixed",
        ),
        pytest.param(
            SessionRunName("eval", STARTED, Unreported.UNKNOWN),
            "eval · 2026-11-18 07:26",
            id="eval-unreported",
        ),
    ],
)
def test_a_session_is_named_by_stage_start_and_short_revision(
    name: SessionRunName, expected: str
) -> None:
    assert render_run_name(name, PLAIN) == expected


def test_evaluation_name_renders_the_same_subject(
    dataset_presentation: DatasetPresentation,
) -> None:
    subject = EditorialTrainingSubject(EditorialPresentation("Graph net run"), dataset_presentation)
    assert render_run_name(EvaluationRunName(subject), PLAIN) == render_run_name(
        TrainingRunName(subject, Untimed()), PLAIN
    )


def test_a_session_over_different_titles_lists_each_once_in_a_stable_order(
    dataset_presentation: DatasetPresentation,
) -> None:
    editorial = EditorialPresentation("Spectral comparison")
    scope = ComparisonScopePresentation(dataset_presentation)
    forward = session_title([editorial, scope, editorial])
    backward = session_title([scope, editorial])
    assert render_session_title(forward, PLAIN) == render_session_title(backward, PLAIN)
    assert render_session_title(forward, PLAIN) == (
        "Spectral comparison; Test problem | CG Errors (k=20, N=100)"
    )
