"""The ``scaling-*`` stages: one per scaling analysis a case declares."""

from __future__ import annotations

from typing import Final

from neuralls.composition.assignments.scaling_inputs import ScalingTarget, scaling_inputs
from neuralls.composition.pipeline.layout import subject_unit_path
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.composition.pipeline.operations.contract import (
    ExperimentOperation,
    MachineUse,
    PlannedOut,
    StagePlan,
)
from neuralls.composition.pipeline.stage_paths import pipeline_paths, unit_location
from neuralls.composition.work import scaling as work
from neuralls.domain.pipeline.operation import SCALING
from neuralls.domain.pipeline.stage import CachedOut
from neuralls.platform.config.analysis_units import narrow_to_analysis
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.analyses import ScalingAnalysis
from neuralls.platform.config.pipeline_files import subject_stage
from neuralls.platform.config.unit_file import SubjectUnit, unit_document
from neuralls.platform.config.unit_writer import analysis_unit_document
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.scaling_tables import SCALING_TABLE_FILES
from neuralls.shared.types import AnalysisId

_LONGEST_SCALING_FILE: Final = max((*SCALING_TABLE_FILES, FIGURE_INDEX_FILE), key=len)
"""The longest file an analysis always writes at its root; its figures lie below, in one
directory per right-hand-side class its points turn out to hold."""


class UnknownExperimentRefError(ValueError):
    """An analysis names an experiment that has no report: no stage writes what it would read.

    The experiment is no case config of the checkout, or one that compares nothing.

    Attributes:
        key: The case config that declares the analysis.
        analysis: The analysis.
        experiment: The experiment it names.
        reported: The experiments that have a report, sorted.
    """

    def __init__(
        self,
        key: CaseConfigKey,
        analysis: AnalysisId,
        experiment: CaseConfigKey,
        reported: tuple[CaseConfigKey, ...],
    ) -> None:
        super().__init__(
            f"Analysis '{analysis}' of '{key}' names the experiment '{experiment}', which has "
            f"no report; the reported experiments are {[str(known) for known in reported]}."
        )
        self.key = key
        self.analysis = analysis
        self.experiment = experiment
        self.reported = reported


def _require_reported_points(
    key: CaseConfigKey, analysis: ScalingAnalysis, checkout: LoadedCheckout
) -> None:
    """Refuse a point whose experiment no report stage writes.

    Raises:
        UnknownExperimentRefError: The first such point.
    """
    for point in analysis.points:
        if point.experiment not in checkout.reported:
            raise UnknownExperimentRefError(
                key, analysis.id, point.experiment, tuple(sorted(checkout.reported, key=str))
            )


def scaling_plan(
    case: LoadedCase, analysis: ScalingAnalysis, checkout: LoadedCheckout
) -> StagePlan:
    """The stage writing one analysis from the reports of its points.

    Its deps are two files inside each point's report directory, a report stage's out in
    another ``dvc.yaml``, so DVC runs those reports first and reruns the analysis only when
    one of the two files changes.
    """
    roots = checkout.roots
    _require_reported_points(case.key, analysis, checkout)
    name = subject_stage(SCALING, analysis.id)
    unit = subject_unit_path(case.key, SCALING, analysis.id)
    return StagePlan(
        name=name,
        unit=unit,
        document=unit_document(
            SCALING,
            SubjectUnit(case.key, analysis.id),
            analysis_unit_document(
                narrow_to_analysis(case.file, analysis.id), unit_location(unit, roots)
            ),
        ),
        inputs=pipeline_paths(scaling_inputs(analysis, roots.repo_root).files, roots, name),
        outs=(
            PlannedOut(
                CachedOut(ScalingTarget(case.key, analysis.id).directory), _LONGEST_SCALING_FILE
            ),
        ),
    )


def plans(case: LoadedCase, checkout: LoadedCheckout) -> tuple[StagePlan, ...]:
    """One stage per analysis of the case; none when it declares none.

    The analysis times nothing, so another machine does not rerun it.

    Raises:
        UnknownExperimentRefError: An analysis names an experiment that has no report.
    """
    return tuple(scaling_plan(case, analysis, checkout) for analysis in case.file.analyses)


OPERATION: Final = ExperimentOperation(SCALING, work.run, MachineUse.FREE, plans)
