"""What a scaling stage reads besides its unit: the one resolver the renderer and the runner share.

The renderer declares a ``scaling-<id>`` stage's deps from `scaling_inputs`, and the analysis
reads exactly what it lists, so the declared and the read inputs cannot drift. They are two
files of each point's report, never a result directory: the report has already checked its
results against the case and its datasets and charged each method its offline cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.analyses import ScalingAnalysis
from neuralls.platform.reporting.methods_file import METHODS_FILE
from neuralls.platform.reporting.report_layout import report_location, scaling_location
from neuralls.platform.reporting.systems_table import SYSTEMS_FILE
from neuralls.shared.types import AnalysisId


@dataclass(frozen=True, slots=True)
class ScalingTarget:
    """One scaling analysis of one case config, which names its output directory.

    Attributes:
        key: The case config that declares the analysis.
        analysis: The analysis.
    """

    key: CaseConfigKey
    analysis: AnalysisId

    @property
    def directory(self) -> RepoPath:
        """``reports/<case>/<config>/scaling/<analysis>``, the stage's one out."""
        return RepoPath(scaling_location(self.key, self.analysis))


@dataclass(frozen=True, slots=True)
class PointReport:
    """The report of one point of a scaling analysis, and the two files of it the analysis reads.

    Attributes:
        experiment: The point's experiment.
        report: Its report directory, relative to the checkout.
        methods: The report's ``methods.toml``.
        systems: The report's ``systems.parquet``.
    """

    experiment: CaseConfigKey
    report: RepoPath
    methods: Path
    systems: Path

    @property
    def files(self) -> tuple[Path, Path]:
        """Both files, in the order a figure card cites them."""
        return (self.methods, self.systems)


@dataclass(frozen=True, slots=True)
class ScalingInputs:
    """The files a scaling stage reads besides its unit.

    Attributes:
        points: The report of each point, in the analysis's order.
    """

    points: tuple[PointReport, ...]

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input path: the two files of each point."""
        return tuple(file for point in self.points for file in point.files)


def scaling_inputs(analysis: ScalingAnalysis, checkout: Path) -> ScalingInputs:
    """What the stage of ``analysis`` reads besides its unit.

    Args:
        analysis: The analysis.
        checkout: The checkout root the reports lie in.
    """
    return ScalingInputs(tuple(_point(point.experiment, checkout) for point in analysis.points))


def _point(experiment: CaseConfigKey, checkout: Path) -> PointReport:
    location = report_location(experiment)
    directory = checkout.joinpath(*location.parts)
    return PointReport(
        experiment, RepoPath(location), directory / METHODS_FILE, directory / SYSTEMS_FILE
    )
