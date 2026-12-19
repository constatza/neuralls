"""In-memory ``ReportSink`` for group reporting: records each group report instead of logging it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.group_outcomes import GroupReport
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.report_scope import System
from neuralls.platform.reporting.figure_metadata import StagedFigure
from neuralls.shared.types import DatasetId


@dataclass(slots=True)
class RecordingReportSink:
    """Keeps each group report beside its presentation, in arrival order.

    Group reporting writes only groups; the other scopes fail loudly so a test
    never passes on a write it did not record.
    """

    outcomes: list[GroupReport] = field(default_factory=list)
    presentations: list[GroupPresentation] = field(default_factory=list)

    def register_method_figures(self, *, datasets: Mapping[DatasetId, DatasetPresentation]) -> None:
        raise AssertionError("this sink records group reports only")

    def report(self, outcome: GroupReport, *, presentation: GroupPresentation) -> None:
        self.outcomes.append(outcome)
        self.presentations.append(presentation)

    def report_system(
        self, scope: System, metrics: Mapping[str, float], figures: Sequence[StagedFigure]
    ) -> None:
        raise AssertionError("this sink records group reports only")

    def finalize(self) -> None:
        raise AssertionError("this sink records group reports only")
