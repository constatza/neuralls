"""A scaling analysis over points read back from their reports."""

from __future__ import annotations

from dataclasses import replace

import pytest

from neuralls.composition.assignments.scaling_points import (
    EmptyPointError,
    ExperimentMachineMismatchError,
    NotHeldOutError,
    PointRead,
    ScalingPointError,
)
from neuralls.composition.assignments.scaling_report import (
    IndistinctSeriesError,
    analyse_scaling,
    figure_inputs,
)
from neuralls.domain.presentation.methods import StandaloneMethodPresentation
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.scientific_description.catalog import ASSIGNMENT, make_fact
from neuralls.shared.scientific_description.models import ScientificDescription, fact_identity
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import AnalysisId
from tests.environment_support import SESSION_MACHINE
from tests.scaling_support import (
    CHEBYSHEV,
    CHEBYSHEV_ITERATIONS,
    JACOBI,
    RHS_CLASS,
    completed,
    failed,
    jacobi_iterations,
    point_read,
)

SMALL = CaseConfigKey("ani-small", "default")
MIDDLE = CaseConfigKey("ani-middle", "default")
LARGE = CaseConfigKey("ani-large", "default")
SIZES = (100, 400, 1600)
TRAINED_ASSIGNMENTS = (1, 2)


@pytest.fixture
def reads() -> tuple[PointRead, ...]:
    """Three sizes of Jacobi and Chebyshev; Chebyshev failed at the middle one."""
    both = (completed(JACOBI), completed(CHEBYSHEV))
    return (
        point_read(SMALL, SIZES[0], both),
        point_read(MIDDLE, SIZES[1], (completed(JACOBI), failed(CHEBYSHEV))),
        point_read(LARGE, SIZES[2], both),
    )


@pytest.fixture
def elsewhere() -> MachineEnvironment:
    """Another machine than the session's."""
    return replace(SESSION_MACHINE, host="another-host")


@pytest.fixture
def moved_reads(
    reads: tuple[PointRead, ...], elsewhere: MachineEnvironment
) -> tuple[PointRead, ...]:
    """``reads`` with the largest point timed on ``elsewhere``."""
    moved = replace(reads[2], methods=replace(reads[2].methods, machine=elsewhere))
    return (*reads[:2], moved)


@pytest.fixture
def unusable_reads(reads: tuple[PointRead, ...]) -> dict[str, tuple[PointRead, ...]]:
    """``reads`` with the middle point made no point: by systems a fit read, by no completed method."""
    return {
        "not-held-out": (
            reads[0],
            point_read(MIDDLE, SIZES[1], (completed(JACOBI),), held_out=False),
            reads[2],
        ),
        "none-completed": (
            reads[0],
            point_read(MIDDLE, SIZES[1], (failed(JACOBI), failed(CHEBYSHEV))),
            reads[2],
        ),
    }


@pytest.fixture
def alike_reads() -> tuple[PointRead, ...]:
    """One point of two trained methods that differ only in a fact no label shows."""
    listed = tuple(
        replace(
            completed(name),
            presentation=StandaloneMethodPresentation(
                ScientificDescription("Net", facts=(make_fact(ASSIGNMENT, assignment),))
            ),
        )
        for name, assignment in zip((JACOBI, CHEBYSHEV), TRAINED_ASSIGNMENTS, strict=True)
    )
    return (point_read(SMALL, SIZES[0], listed),)


def test_a_method_that_failed_at_one_size_has_no_row_there(reads: tuple[PointRead, ...]) -> None:
    """Its series holds the sizes it completed, and its slope is fitted over those."""
    result = analyse_scaling(reads)
    iterations = result.tables.series.filter(metric=MetricId.ITERATIONS.value)
    slopes = result.tables.slopes.filter(metric=MetricId.ITERATIONS.value)

    assert (
        result.machine,
        iterations.select("series", "point", "n_dofs", "method", "mean_over_systems").rows(),
        slopes.select("series", "recipe", "slope_status", "n_sizes").rows(),
        [round(slope, 6) for slope in slopes["slope"]],
    ) == (
        SESSION_MACHINE,
        [
            (0, 0, 100, "chebyshev", CHEBYSHEV_ITERATIONS),
            (0, 2, 1600, "chebyshev", CHEBYSHEV_ITERATIONS),
            *((1, point, n, "jacobi", jacobi_iterations(n)) for point, n in enumerate(SIZES)),
        ],
        [(0, RHS_CLASS, "fitted", 2), (1, RHS_CLASS, "fitted", 3)],
        [0.0, 0.5],
    )


def test_points_timed_on_two_machines_are_refused_by_their_experiments(
    moved_reads: tuple[PointRead, ...], elsewhere: MachineEnvironment
) -> None:
    with pytest.raises(ExperimentMachineMismatchError) as raised:
        analyse_scaling(moved_reads)

    assert (
        raised.value.first,
        raised.value.other,
        raised.value.first_machine,
        raised.value.other_machine,
    ) == (SMALL, LARGE, SESSION_MACHINE, elsewhere)


@pytest.mark.parametrize(
    ("case", "error", "fields"),
    [
        ("not-held-out", NotHeldOutError, {"systems": ("s0", "s1")}),
        ("none-completed", EmptyPointError, {}),
    ],
)
def test_an_experiment_that_is_no_point_is_refused_by_its_name(
    unusable_reads: dict[str, tuple[PointRead, ...]],
    case: str,
    error: type[ScalingPointError],
    fields: dict[str, object],
) -> None:
    with pytest.raises(error) as raised:
        analyse_scaling(unusable_reads[case])

    assert (
        raised.value.experiment,
        {name: getattr(raised.value, name) for name in fields},
    ) == (MIDDLE, fields)


def test_two_methods_a_figure_would_label_alike_are_refused_with_what_tells_them_apart(
    alike_reads: tuple[PointRead, ...], notation: NotationPolicy
) -> None:
    with pytest.raises(IndistinctSeriesError) as raised:
        figure_inputs(
            AnalysisId("dofs"), alike_reads, analyse_scaling(alike_reads), ((),), notation
        )

    # Series are numbered by method name: "chebyshev" holds the second assignment.
    assert (raised.value.analysis, raised.value.recipe, raised.value.differing) == (
        AnalysisId("dofs"),
        RHS_CLASS,
        tuple(
            (fact_identity(make_fact(ASSIGNMENT, assignment)),)
            for assignment in reversed(TRAINED_ASSIGNMENTS)
        ),
    )
