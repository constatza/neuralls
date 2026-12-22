"""Session titles and timestamps reject malformed inputs where they are constructed."""

from __future__ import annotations

import pytest

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.run_names import RunTimestamp
from neuralls.domain.presentation.titles import (
    ComparisonScopePresentation,
    session_title,
)


def test_a_timestamp_must_be_one_printable_line() -> None:
    for text in ("", "  ", "two\nlines"):
        with pytest.raises(ValueError):
            RunTimestamp(text)


def test_a_session_over_one_title_has_that_title(dataset_presentation: DatasetPresentation) -> None:
    scope = ComparisonScopePresentation(dataset_presentation)
    assert session_title([scope, scope]) == scope


def test_a_session_without_titles_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one title"):
        session_title([])
