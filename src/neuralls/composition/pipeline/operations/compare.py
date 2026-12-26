"""The ``compare-*`` stages: one per method of an experiment that compares anything."""

from __future__ import annotations

from typing import Final

from neuralls.composition.assignments.compare_inputs import CompareInputs, compare_inputs
from neuralls.composition.assignments.compare_units import CompareUnit, compare_units
from neuralls.composition.pipeline.layout import subject_unit_path
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.composition.pipeline.operations.contract import (
    ExperimentOperation,
    MachineUse,
    PlannedOut,
    StagePlan,
)
from neuralls.composition.pipeline.stage_paths import pipeline_paths, unit_location
from neuralls.composition.work import compare as work
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import CachedOut
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.pipeline_files import subject_stage
from neuralls.platform.config.unit_file import SubjectUnit, unit_document
from neuralls.platform.config.unit_writer import cited_units, compare_unit_document
from neuralls.platform.reporting.result_directory import RESULT_FILES
from neuralls.platform.reporting.result_envelope import result_location
from neuralls.platform.storage.trained_model import TrainedModels

_LONGEST_RESULT_FILE: Final = max((path.as_posix() for path in RESULT_FILES), key=len)


def compare_plan(
    key: CaseConfigKey, loaded: CompareUnit, inputs: CompareInputs, roots: SymbolicRoots
) -> StagePlan:
    """The stage running one method into its result directory; its solves are timed."""
    name = subject_stage(COMPARE, loaded.name)
    unit = subject_unit_path(key, COMPARE, loaded.name)
    return StagePlan(
        name=name,
        unit=unit,
        document=unit_document(
            COMPARE,
            SubjectUnit(key, loaded.name),
            compare_unit_document(loaded.case, unit_location(unit, roots)),
        ),
        inputs=(*cited_units(loaded.case), *pipeline_paths(inputs.files, roots, name)),
        outs=(
            PlannedOut(
                CachedOut(RepoPath(result_location(key, COMPARE, loaded.name))),
                _LONGEST_RESULT_FILE,
            ),
        ),
        machine=MachineUse.TIMED,
    )


def plans(case: LoadedCase, checkout: LoadedCheckout) -> tuple[StagePlan, ...]:
    """One stage per compare method; none when the case plans no system.

    Raises:
        DuplicateMethodNameError: Two methods share a result identifier.
        StrayPathError: An input is under no data root and outside the checkout.
    """
    if not case.plans_systems:
        return ()
    roots = checkout.roots
    config_dir = case.config_dir(roots)
    models = TrainedModels(case.key, roots.settings.output_dir, roots.repo_root)
    return tuple(
        compare_plan(
            case.key, unit, compare_inputs(unit.case, config_dir, roots.settings, models), roots
        )
        for unit in compare_units(case.config, config_dir, roots.settings)
    )


OPERATION: Final = ExperimentOperation(COMPARE, work.run, plans)
