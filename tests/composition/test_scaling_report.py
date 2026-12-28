"""A scaling analysis over points read back from their reports."""

from __future__ import annotations

from dataclasses import replace

import pytest

from neuralls.composition.assignments.scaling_report import PointRead, analyse_scaling
from neuralls.domain.benchmarking.scaling import NotHeldOutError
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.stored_benchmark import MachineMismatchError
from tests.environment_support import SESSION_MACHINE
from tests.scaling_support import (
    CHEBYSHEV,
    CHEBYSHEV_ITERATIONS,
    JACOBI,
    completed,
    failed,
    jacobi_iterations,
    point_read,
)

SMALL = CaseConfigKey("ani-small", "default")
MIDDLE = CaseConfigKey("ani-middle", "default")
LARGE = CaseConfigKey("ani-large", "default")
SIZES = (100, 400, 1600)


@pytest.fixture
def reads() -> tuple[PointRead, ...]:
    """Three sizes of Jacobi and Chebyshev; Chebyshev failed at the middle one."""
    both = (completed(JACOBI), completed(CHEBYSHEV))
    return (
        point_read(SMALL, SIZES[0], both),
        point_read(MIDDLE, SIZES[1], (completed(JACOBI), failed(CHEBYSHEV))),
        point_read(LARGE, SIZES[2], both),
    )


def test_a_method_that_failed_at_one_size_has_no_row_there(reads: tuple[PointRead, ...]) -> None:
    """Its series holds the sizes it completed, and its slope is fitted over those."""
    result = analyse_scaling(reads)
    iterations = result.tables.series.filter(metric=MetricId.ITERATIONS.value)
    slopes = result.tables.slopes.filter(metric=MetricId.ITERATIONS.value)

    assert (
        result.machine,
        iterations.select("series", "point", "n_dofs", "method", "mean_over_systems").rows(),
        slopes.select("series", "slope_status", "n_points").rows(),
        [round(slope, 6) for slope in slopes["slope"]],
    ) == (
        SESSION_MACHINE,
        [
            (0, 0, 100, "chebyshev", CHEBYSHEV_ITERATIONS),
            (0, 2, 1600, "chebyshev", CHEBYSHEV_ITERATIONS),
            *((1, point, n, "jacobi", jacobi_iterations(n)) for point, n in enumerate(SIZES)),
        ],
        [(0, "fitted", 2), (1, "fitted", 3)],
        [0.0, 0.5],
    )


def test_points_timed_on_two_machines_are_refused(reads: tuple[PointRead, ...]) -> None:
    elsewhere = replace(SESSION_MACHINE, host="another-host")
    moved = replace(reads[2], methods=replace(reads[2].methods, machine=elsewhere))

    with pytest.raises(MachineMismatchError) as raised:
        analyse_scaling((*reads[:2], moved))

    assert (
        raised.value.first,
        raised.value.other,
        raised.value.first_machine,
        raised.value.other_machine,
    ) == (SMALL, LARGE, SESSION_MACHINE, elsewhere)


def test_a_point_with_a_system_a_fit_could_have_read_is_refused(
    reads: tuple[PointRead, ...],
) -> None:
    fitted = point_read(MIDDLE, SIZES[1], (completed(JACOBI),), held_out=False)

    with pytest.raises(NotHeldOutError) as raised:
        analyse_scaling((reads[0], fitted, reads[2]))

    assert (raised.value.point, raised.value.systems) == (1, ("s0", "s1"))
