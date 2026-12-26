"""The ``train-*`` stages: one per assignment of an experiment that dlkit trains."""

from __future__ import annotations

from typing import Final

from neuralls.composition.assignments.train_inputs import TrainInputs, train_inputs
from neuralls.composition.assignments.train_units import TrainUnit, train_units
from neuralls.composition.pipeline.layout import subject_unit_path
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.composition.pipeline.operations.contract import (
    ExperimentOperation,
    MachineUse,
    PlannedOut,
    StagePlan,
)
from neuralls.composition.pipeline.stage_paths import pipeline_paths, unit_location
from neuralls.composition.work import train as work
from neuralls.domain.pipeline.operation import TRAIN
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import CachedOut, UncachedOut
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.pipeline_files import subject_stage
from neuralls.platform.config.unit_file import SubjectUnit, unit_document
from neuralls.platform.config.unit_writer import cited_units, train_unit_document
from neuralls.platform.storage.trained_model import checkpoint_location, fit_record_location


def train_plan(
    key: CaseConfigKey, loaded: TrainUnit, inputs: TrainInputs, roots: SymbolicRoots
) -> StagePlan:
    """The stage training one assignment: it writes the checkpoint and the fit record.

    The fit record keeps the training's wall time, so the stage is timed.
    """
    name = subject_stage(TRAIN, loaded.assignment)
    unit = subject_unit_path(key, TRAIN, loaded.assignment)
    return StagePlan(
        name=name,
        unit=unit,
        document=unit_document(
            TRAIN,
            SubjectUnit(key, loaded.assignment),
            train_unit_document(loaded.case, unit_location(unit, roots)),
        ),
        inputs=(*cited_units(loaded.case), *pipeline_paths(inputs.files, roots, name)),
        outs=(
            PlannedOut(
                UncachedOut(
                    RootedPath(DataRoot.OUTPUT, checkpoint_location(key, loaded.assignment))
                )
            ),
            PlannedOut(CachedOut(RepoPath(fit_record_location(key, loaded.assignment)))),
        ),
        machine=MachineUse.TIMED,
    )


def plans(case: LoadedCase, checkout: LoadedCheckout) -> tuple[StagePlan, ...]:
    """One stage per trained assignment; none for a case of POD recipes or no assignments.

    Raises:
        StrayPathError: An input is under no data root and outside the checkout.
    """
    roots = checkout.roots
    config_dir = case.config_dir(roots)
    return tuple(
        train_plan(
            case.key,
            unit,
            train_inputs(unit, config_dir, roots.settings),
            roots,
        )
        for unit in train_units(case.config, config_dir, roots.settings)
    )


OPERATION: Final = ExperimentOperation(TRAIN, work.run, plans)
