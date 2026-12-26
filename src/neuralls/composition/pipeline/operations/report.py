"""The ``report`` stage: one per experiment that compares anything."""

from __future__ import annotations

from typing import Final

from neuralls.composition.assignments.assignment_subjects import case_notation
from neuralls.composition.assignments.report_inputs import (
    ReportInputs,
    ReportTarget,
    report_inputs,
)
from neuralls.composition.pipeline.distinct_methods import require_distinct_methods
from neuralls.composition.pipeline.layout import experiment_unit_path
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.composition.pipeline.operations.contract import (
    ExperimentOperation,
    MachineUse,
    PlannedOut,
    StagePlan,
)
from neuralls.composition.pipeline.stage_paths import (
    pipeline_path,
    pipeline_paths,
    unit_location,
)
from neuralls.composition.work import report as work
from neuralls.domain.pipeline.operation import REPORT
from neuralls.domain.pipeline.paths import RepoPath, RootedPath
from neuralls.domain.pipeline.stage import CachedOut, StageName
from neuralls.platform.config.pipeline_files import whole_stage
from neuralls.platform.config.unit_file import ExperimentUnit, unit_document
from neuralls.platform.config.unit_writer import cited_units, report_unit_document
from neuralls.platform.config.units import report_unit
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.storage.generation_timing import dataset_timing_location
from neuralls.shared.types import DatasetId


class FitDatasetNotRenderedError(ValueError):
    """A report charging a fit dataset's generation that no dataset stage writes.

    The fit dataset is in no case's datasets, so no stage writes its generation timing and
    DVC could neither order nor run the report.

    Attributes:
        stage: The report stage.
        path: The generation timing it reads.
    """

    def __init__(self, stage: StageName, path: RepoPath | RootedPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} reads the generation timing '{path.render()}' of a fit "
            "dataset that no dataset stage writes; list the dataset in a case's datasets."
        )
        self.stage = stage
        self.path = path


def _require_fit_timings_rendered(
    inputs: ReportInputs, checkout: LoadedCheckout, name: StageName
) -> None:
    """Refuse a fit dataset whose generation timing no dataset stage writes.

    Raises:
        FitDatasetNotRenderedError: Such a dataset.
    """
    written = {
        RepoPath(dataset_timing_location(DatasetId(config.id))) for config in checkout.datasets
    }
    for timing in inputs.fit_timings.values():
        path = pipeline_path(timing, checkout.roots, name)
        if path not in written:
            raise FitDatasetNotRenderedError(name, path)


def plans(case: LoadedCase, checkout: LoadedCheckout) -> tuple[StagePlan, ...]:
    """The experiment's report stage; none when it plans no system.

    Its deps include every method's result directory, each a compare stage's out, so DVC runs
    the report after its compare stages, and each fit dataset's generation timing, a dataset
    stage's out. The report times nothing, so another machine does not rerun it.

    Raises:
        IndistinctExperimentMethodsError: The report could not tell two of its methods apart.
        FitDatasetNotRenderedError: It charges a fit dataset no dataset stage writes.
        StrayPathError: An input is under no data root and outside the checkout.
        Every error of `report_inputs`.
    """
    if not case.plans_systems:
        return ()
    roots, target = checkout.roots, ReportTarget(case.key)
    name = whole_stage(REPORT)
    narrowed = report_unit(case.config)
    inputs = report_inputs(
        narrowed,
        case.config_dir(roots),
        roots.settings,
        checkout=roots.repo_root,
        target=target,
    )
    require_distinct_methods(case.key, inputs.methods, case_notation(narrowed))
    _require_fit_timings_rendered(inputs, checkout, name)
    unit = experiment_unit_path(case.key, REPORT)
    return (
        StagePlan(
            name=name,
            unit=unit,
            document=unit_document(
                REPORT,
                ExperimentUnit(case.key),
                report_unit_document(narrowed, unit_location(unit, roots)),
            ),
            inputs=(*cited_units(narrowed), *pipeline_paths(inputs.files, roots, name)),
            outs=(PlannedOut(CachedOut(target.report), str(FIGURE_INDEX_FILE)),),
        ),
    )


OPERATION: Final = ExperimentOperation(REPORT, work.run, MachineUse.FREE, plans)
