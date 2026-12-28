"""The ``ReportSink`` adapter that writes a report into a directory, and nothing once finalized."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import assert_never

import polars as pl

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.group_outcomes import (
    RecipeProfileReport,
    WorkloadMixtureReport,
)
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.report_scope import (
    System,
)
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.reporting.figure_metadata import (
    StagedFigure,
)
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.open_report import FinalizedReport, OpenReport
from neuralls.platform.reporting.stored_benchmark import (
    ReadOutcome,
    StoredMethod,
)
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import DatasetId


class ReportFinalizedError(RuntimeError):
    """A report was written to, or finalized, after its figure index was written."""


@dataclass(slots=True)
class FileReportSink:
    """The ``ReportSink`` adapter that writes a report into its root directory until finalized.

    ``notation`` is the case's symbol policy and ``figure_style`` its figure layout.
    ``methods`` are the completed methods every figure is computed from, and ``results`` every
    method's result as ``methods.toml`` lists it. ``machine`` is the machine every method was
    timed on, cited in every figure card; ``split_records`` are the datasets' pinned splits,
    written beside the index; ``datasets`` presents each dataset, for the run names. Figures drawn outside ``root`` (a system's, drawn by the caller)
    are copied in.
    """

    root: Path
    notation: NotationPolicy
    machine: MachineEnvironment
    methods: Sequence[StoredMethod]
    results: Sequence[ReadOutcome]
    split_records: Sequence[DatasetSplitRecord]
    datasets: Mapping[DatasetId, DatasetPresentation]
    figure_style: FigureStyleConfig = field(default_factory=FigureStyleConfig)
    _state: OpenReport | FinalizedReport = field(init=False)

    def __post_init__(self) -> None:
        """Open the report: nothing is written yet."""
        self._state = OpenReport(
            FigureRecorder(self.root, self.notation, self.machine),
            self.notation,
            self.figure_style,
            self.methods,
            self.results,
            self.split_records,
            self.datasets,
        )

    def _open(self) -> OpenReport:
        match self._state:
            case OpenReport() as open_report:
                return open_report
            case FinalizedReport():
                raise ReportFinalizedError("cannot write to a finalized report")
            case unreachable:
                assert_never(unreachable)

    def register_method_figures(self, *, datasets: Mapping[DatasetId, DatasetPresentation]) -> None:
        """Draw each method's convergence histories from its stored table into the root."""
        self._open().register_method_figures(datasets=datasets)

    def report(
        self,
        outcome: RecipeProfileReport | WorkloadMixtureReport,
        *,
        presentation: GroupPresentation,
    ) -> None:
        """Write explicit counts and the supported failure-aware plots into the group's scope."""
        self._open().report(outcome, presentation=presentation)

    def report_system(
        self, scope: System, metrics: Mapping[str, float], figures: Sequence[StagedFigure]
    ) -> None:
        """Write one system's per-method metrics and figures into its RHS type's directory."""
        self._open().report_system(scope, metrics, figures)

    def write_systems(self, systems: pl.DataFrame) -> None:
        """Write the systems view of the completed methods, with their facts, at the root."""
        self._open().write_systems(systems)

    def finalize(self) -> None:
        """Write the figure index; the report accepts nothing afterwards."""
        self._state = self._open().finalize()
