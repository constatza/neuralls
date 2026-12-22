"""Stage units: a case config narrowed to what one training, compare method or the report reads.

Training runs once per assignment, compare once per method and the report once per case, each
on its own unit, so an edit to a part of the case a stage never reads leaves that stage's
unit, and so its result, unchanged. The report settings live only in the report unit, so
restyling a report never retrains or reruns a compare. The notation lives in the report unit and
in each train unit, whose run names it renders; no compare unit carries it.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import assert_never

from neuralls.platform.config.models.experiments import (
    AssignmentEntry,
    CaseConfig,
    CompareSettings,
    ComparisonRegistryEntry,
    ComparisonSweepEntry,
    DatasetEntry,
    JobEntry,
    ReportSettings,
)
from neuralls.platform.config.models.preconditioner import referenced_assignment_ids
from neuralls.platform.config.models.presentation import ScientificLabelsConfig
from neuralls.shared.types import AssignmentId, PreconditionerName


@dataclass(frozen=True, slots=True)
class PreconditionerMethod:
    """A method declared in ``[comparison_baseline] preconditioners``, by its ``name``."""

    name: PreconditionerName


@dataclass(frozen=True, slots=True)
class AssignmentMethod:
    """A method compare generates from an ``[[assignments]]`` entry no preconditioner claims."""

    assignment_id: AssignmentId


type CompareMethod = PreconditionerMethod | AssignmentMethod
"""One method compare solves with: a declared preconditioner or an unclaimed assignment."""


class UnknownCompareMethodError(ValueError):
    """The method is none of the case's compare methods."""

    def __init__(self, method: CompareMethod, available: tuple[CompareMethod, ...]) -> None:
        self.method = method
        self.available = available
        super().__init__(f"{method} is no compare method of the case; its methods are {available}")


class UnknownAssignmentError(ValueError):
    """The assignment is none of the case's ``[[assignments]]``.

    Attributes:
        assignment: The assignment asked for.
        available: The case's assignments, in case order.
    """

    def __init__(self, assignment: AssignmentId, available: tuple[AssignmentId, ...]) -> None:
        self.assignment = assignment
        self.available = available
        super().__init__(
            f"{assignment!r} is no assignment of the case; its assignments are {available}"
        )


def narrow_to_assignment(case: CaseConfig, assignment: AssignmentId) -> CaseConfig:
    """The train unit of one assignment: the case with only what training reads.

    Kept: the assignment (its ``display_name`` titles the training runs), its job (path and
    ``architecture``, which names an untitled assignment's runs), its dataset (source) and the
    notation the run names are rendered with. Dropped: the systems (``comparisons``,
    ``comparison_sweeps``) and the job's and dataset's ``display_name``, which training never
    reads; the compare and report settings are at their defaults, so retuning a solve or
    restyling a report never retrains.

    Raises:
        UnknownAssignmentError: ``assignment`` is none of ``case.assignments``.
    """
    assignments = [entry for entry in case.assignments if entry.id == assignment]
    if not assignments:
        raise UnknownAssignmentError(
            assignment, tuple(AssignmentId(entry.id) for entry in case.assignments)
        )
    return _validated_case(
        datasets=[
            entry.model_copy(update={"display_name": None})
            for entry in _datasets_named(case.datasets, assignments, set())
        ],
        jobs=[
            entry.model_copy(update={"display_name": None})
            for entry in _jobs_named(case.jobs, assignments)
        ],
        comparisons=(),
        comparison_sweeps=(),
        assignments=assignments,
        compare=CompareSettings(),
        report=ReportSettings(),
        presentation=case.presentation,
    )


def compare_methods(case: CaseConfig) -> tuple[CompareMethod, ...]:
    """Every method compare solves with, in case order: preconditioners, then assignments.

    A preconditioner name appears once even when two entries share it; such a pair is one
    result identity, which ``composition/assignments/compare_units.py`` refuses. An
    assignment that a preconditioner's checkpoint ref names is that preconditioner's
    model, not a method of its own.
    """
    claimed = set(referenced_assignment_ids(case.compare.preconditioners))
    names = dict.fromkeys(PreconditionerName(spec.name) for spec in case.compare.preconditioners)
    return (
        *(PreconditionerMethod(name) for name in names),
        *(
            AssignmentMethod(AssignmentId(entry.id))
            for entry in case.assignments
            if entry.id not in claimed
        ),
    )


def narrow_to_method(case: CaseConfig, method: CompareMethod) -> CaseConfig:
    """The compare unit of one method: the case with only what solving with it reads.

    Kept: the method's preconditioner entries or its assignment, the assignments the
    preconditioner's checkpoint refs name, their jobs, the datasets those assignments,
    ``comparisons`` and ``comparison_sweeps`` name, both system lists and every other
    compare setting. The report settings and the notation are at their defaults.

    Raises:
        UnknownCompareMethodError: ``method`` is not in ``compare_methods(case)``.
    """
    available = compare_methods(case)
    if method not in available:
        raise UnknownCompareMethodError(method, available)
    match method:
        case PreconditionerMethod(name=name):
            preconditioners = [spec for spec in case.compare.preconditioners if spec.name == name]
            assignment_ids: Collection[AssignmentId] = referenced_assignment_ids(preconditioners)
        case AssignmentMethod(assignment_id=assignment_id):
            preconditioners = []
            assignment_ids = (assignment_id,)
        case _ as unreachable:
            assert_never(unreachable)
    assignments = [entry for entry in case.assignments if entry.id in assignment_ids]
    return _validated_case(
        datasets=_datasets_named(case.datasets, assignments, _system_dataset_ids(case)),
        jobs=_jobs_named(case.jobs, assignments),
        comparisons=case.comparisons,
        comparison_sweeps=case.comparison_sweeps,
        assignments=assignments,
        compare=case.compare.model_copy(update={"preconditioners": preconditioners}),
        report=ReportSettings(),
        presentation=ScientificLabelsConfig(),
    )


def report_unit(case: CaseConfig) -> CaseConfig:
    """The report unit: the case's methods, its datasets, the report settings and the notation.

    Kept: every preconditioner entry and every assignment with its job and dataset, which
    is what naming each method reads (an assignment-generated method is named from its
    job config and its dataset directory), the datasets the systems are drawn from, whose
    pinned splits the report records, plus ``report`` and ``presentation``. Dropped to their
    defaults: the systems (``comparisons``, ``comparison_sweeps``) and the compare settings
    other than the method list, since the report reads the planned systems, solver settings
    and results from what compare stored.
    """
    return _validated_case(
        datasets=_datasets_named(case.datasets, case.assignments, _system_dataset_ids(case)),
        jobs=_jobs_named(case.jobs, case.assignments),
        comparisons=(),
        comparison_sweeps=(),
        assignments=case.assignments,
        compare=CompareSettings(preconditioners=case.compare.preconditioners),
        report=case.report,
        presentation=case.presentation,
    )


def _system_dataset_ids(case: CaseConfig) -> set[str]:
    """The datasets ``comparisons`` and ``comparison_sweeps`` draw their systems from."""
    return {
        *(entry.matrix_dataset for entry in case.comparisons),
        *(entry.matrix_dataset for entry in case.comparison_sweeps),
    }


def _datasets_named(
    datasets: Sequence[DatasetEntry],
    assignments: Sequence[AssignmentEntry],
    other_ids: set[str],
) -> list[DatasetEntry]:
    """The dataset entries the assignments or ``other_ids`` name, in case order."""
    named = {*other_ids, *(entry.dataset_id for entry in assignments)}
    return [entry for entry in datasets if entry.id in named]


def _jobs_named(jobs: Sequence[JobEntry], assignments: Sequence[AssignmentEntry]) -> list[JobEntry]:
    """The job entries the assignments name, in case order."""
    named = {entry.job_id for entry in assignments}
    return [entry for entry in jobs if entry.id in named]


def _validated_case(
    *,
    datasets: Sequence[DatasetEntry],
    jobs: Sequence[JobEntry],
    comparisons: Sequence[ComparisonRegistryEntry],
    comparison_sweeps: Sequence[ComparisonSweepEntry],
    assignments: Sequence[AssignmentEntry],
    compare: CompareSettings,
    report: ReportSettings,
    presentation: ScientificLabelsConfig,
) -> CaseConfig:
    """A case built from already validated parts, with every case-level validator rerun.

    The parts are the original case's validated entries, so only the case-level checks
    (unique ids, every reference defined) can newly fail; validating by field name reruns
    exactly those, where ``model_copy`` would skip them.
    """
    return CaseConfig.model_validate(
        {
            "datasets": list(datasets),
            "jobs": list(jobs),
            "comparisons": list(comparisons),
            "comparison_sweeps": list(comparison_sweeps),
            "assignments": list(assignments),
            "compare": compare,
            "report": report,
            "presentation": presentation,
        },
        by_name=True,
    )
