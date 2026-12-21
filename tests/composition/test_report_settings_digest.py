"""A report is reused only for the report settings it was drawn with."""

from __future__ import annotations

import pytest

from neuralls.composition.assignments.comparison_report import _short_digest
from neuralls.domain.benchmarking.selection import ConfiguredReference
from neuralls.platform.config.models.experiments import ReportSettings
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.shared.types import PreconditionerName


@pytest.mark.parametrize(
    "changed",
    [
        ReportSettings(reference_preconditioner=ConfiguredReference(PreconditionerName("jacobi"))),
        ReportSettings(figure_style=FigureStyleConfig(show_titles=True)),
    ],
    ids=["reference", "figure-style"],
)
def test_the_report_settings_digest_changes_with_each_report_setting(
    changed: ReportSettings,
) -> None:
    assert _short_digest(changed) != _short_digest(ReportSettings())
