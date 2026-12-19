"""ECDF and performance-profile series over the observation view."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import polars as pl
import pytest

from neuralls.domain.benchmarking.profiles import (
    PLANNED_SCHEMA,
    PROFILE_SERIES_SCHEMA,
    ProfileSeries,
    ecdf_series,
    performance_series,
)
from neuralls.domain.solver.models.benchmark_events import SolveConverged
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.observations import observations_of_methods
from neuralls.shared.types import PreconditionerName
from tests import observation_support
from tests.observation_support import (
    AMG,
    BROKEN,
    JACOBI,
    MethodEvents,
    solved_row,
    synthetic_observations,
    unconverged_row,
)

type CurveValues = dict[str, list[float]]

ECDF_BUDGETS: tuple[tuple[MetricId, CurveValues], ...] = (
    (
        MetricId.ITERATIONS,
        {AMG: [2, 3, 5, 8], JACOBI: [4, 6, 8, 10, 12, 14, 16, 18, 20], BROKEN: []},
    ),
    (
        MetricId.SOLVE_S,
        {
            AMG: [1.0, 2.0, 3.0, 4.0],
            JACOBI: [0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            BROKEN: [],
        },
    ),
    (
        # solve time plus the setup of the matrix over its planned RHS: amg m1 +6/3, m2 +12/3;
        # jacobi m1 +1/3, m2 +2/3, m3 +0.1/2, m4 +0.2/1
        MetricId.ONLINE_AMORTIZED_S,
        {
            AMG: [3.0, 4.0, 5.0, 8.0],
            JACOBI: [0.15, 0.25, 0.5, 0.5 + 1 / 3, 0.6 + 1 / 3, 0.7 + 1 / 3]
            + [0.8 + 2 / 3, 0.9 + 2 / 3, 1.0 + 2 / 3],
            BROKEN: [],
        },
    ),
)
"""The budgets at which each method solved a system; ``broken`` never solved one."""

PROFILE_RATIOS: tuple[tuple[MetricId, CurveValues], ...] = (
    (
        # amg is best on the four systems both solved; jacobi is best on the five only it solved
        # and has ratios 10/2, 12/5, 14/3, 16/8 on the others
        MetricId.ITERATIONS,
        {AMG: [1.0] * 4, JACOBI: [1.0] * 5 + [2.0, 2.4, 14 / 3, 5.0], BROKEN: []},
    ),
    (
        # jacobi is fastest everywhere; amg has ratios 1.0/0.5, 2.0/0.6, 3.0/0.7, 4.0/0.8
        MetricId.SOLVE_S,
        {AMG: [2.0, 2.0 / 0.6, 3.0 / 0.7, 5.0], JACOBI: [1.0] * 9, BROKEN: []},
    ),
    (
        # jacobi is fastest everywhere; amg has ratios 3/(0.5+1/3), 4/(0.6+1/3), 5/(0.7+1/3),
        # 8/(0.8+2/3)
        MetricId.ONLINE_AMORTIZED_S,
        {
            AMG: [3 / (0.5 + 1 / 3), 4 / (0.6 + 1 / 3), 5 / (0.7 + 1 / 3), 8 / (0.8 + 2 / 3)],
            JACOBI: [1.0] * 9,
            BROKEN: [],
        },
    ),
)
"""The factors to the best method at which each method solved a system."""

N_SOLVED = {AMG: 4, JACOBI: 9, BROKEN: 0}
N_PLANNED = 9


@pytest.fixture
def zero_iteration_events(
    unbalanced_events: Mapping[PreconditionerName, MethodEvents],
) -> Mapping[PreconditionerName, MethodEvents]:
    """The unbalanced events where ``amg`` converges system ``m1-0`` at the initial guess.

    ``amg`` needs 0 iterations there and ``jacobi`` 10, so the best iteration count of ``m1-0``
    is 0 and a ratio to it is undefined.
    """
    amg = unbalanced_events[observation_support.AMG]
    attempts = tuple(
        replace(attempt, outcome=SolveConverged(0, 1e-9))
        if attempt.system_id == "m1-0"
        else attempt
        for attempt in amg.solve_attempts
    )
    return {**unbalanced_events, amg.method: replace(amg, solve_attempts=attempts)}


@pytest.fixture
def zero_iteration_observations(
    zero_iteration_events: Mapping[PreconditionerName, MethodEvents],
) -> pl.DataFrame:
    """The observation view of ``zero_iteration_events``."""
    return observations_of_methods(
        {method: events.frames() for method, events in zero_iteration_events.items()}
    )


def _x(series: ProfileSeries, method: str) -> list[float]:
    return series.frame.filter(pl.col("method") == method)["x"].to_list()


def _fractions(series: ProfileSeries, method: str) -> list[float]:
    return series.frame.filter(pl.col("method") == method)["fraction"].to_list()


def _planned(series: ProfileSeries, method: str) -> dict[str, object]:
    return series.planned.filter(pl.col("method") == method).row(0, named=True)


def _assert_curves(series: ProfileSeries, expected: CurveValues) -> None:
    """Every method's curve rises by 1/9 per system, tied values sharing their whole tie."""
    assert sorted(series.planned["method"]) == sorted(expected)
    for method, values in expected.items():
        ascending = sorted(values)
        assert _x(series, method) == pytest.approx(ascending)
        assert _fractions(series, method) == pytest.approx(
            [sum(v <= x for v in ascending) / N_PLANNED for x in ascending]
        )
        assert _planned(series, method) == {
            "method": method,
            "n_planned": N_PLANNED,
            "n_solved": N_SOLVED[method],
        }


@pytest.mark.parametrize(("metric", "expected"), ECDF_BUDGETS)
def test_ecdf_series_lists_the_budget_of_every_solved_system(
    unbalanced_observations: pl.DataFrame, metric: MetricId, expected: CurveValues
) -> None:
    series = ecdf_series(unbalanced_observations, metric)

    _assert_curves(series, expected)
    assert series.n_excluded_zero_best == 0


@pytest.mark.parametrize(("metric", "expected"), PROFILE_RATIOS)
def test_performance_series_lists_the_factor_to_the_best_method(
    unbalanced_observations: pl.DataFrame, metric: MetricId, expected: CurveValues
) -> None:
    series = performance_series(unbalanced_observations, metric)

    _assert_curves(series, expected)
    assert series.n_excluded_zero_best == 0


def test_series_frames_have_the_declared_schemas(unbalanced_observations: pl.DataFrame) -> None:
    for series in (
        ecdf_series(unbalanced_observations, MetricId.SOLVE_S),
        performance_series(unbalanced_observations, MetricId.SOLVE_S),
    ):
        assert series.frame.schema == pl.Schema(PROFILE_SERIES_SCHEMA)
        assert series.planned.schema == pl.Schema(PLANNED_SCHEMA)


def test_a_matrix_unit_metric_is_rejected(unbalanced_observations: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="setup_s"):
        ecdf_series(unbalanced_observations, MetricId.SETUP_S)
    with pytest.raises(ValueError, match="setup_s"):
        performance_series(unbalanced_observations, MetricId.SETUP_S)


def test_a_zero_best_system_leaves_numerator_and_denominator_of_every_method(
    zero_iteration_observations: pl.DataFrame,
) -> None:
    """``amg`` converges ``m1-0`` in 0 iterations, so no ratio to the best count exists there.

    Keeping that system in every denominator while giving it no ratio would lower every method's
    curve for a reason that is nobody's failure; the series drops it from numerator and
    denominator of every method and reports how many it dropped.
    """
    series = performance_series(zero_iteration_observations, MetricId.ITERATIONS)

    assert series.n_excluded_zero_best == 1
    assert _planned(series, AMG) == {"method": AMG, "n_planned": 8, "n_solved": 3}
    assert _planned(series, JACOBI) == {"method": JACOBI, "n_planned": 8, "n_solved": 8}
    assert _planned(series, BROKEN) == {"method": BROKEN, "n_planned": 8, "n_solved": 0}
    assert _x(series, AMG) == pytest.approx([1.0, 1.0, 1.0])
    assert _fractions(series, AMG) == pytest.approx([3 / 8] * 3)
    assert _x(series, JACOBI) == pytest.approx([1.0] * 5 + [2.0, 2.4, 14 / 3])
    assert _fractions(series, JACOBI)[-1] == 1.0


def test_a_zero_iteration_solve_stays_in_the_absolute_ecdf(
    zero_iteration_observations: pl.DataFrame,
) -> None:
    series = ecdf_series(zero_iteration_observations, MetricId.ITERATIONS)

    assert series.n_excluded_zero_best == 0
    assert _x(series, AMG)[0] == 0.0
    assert _planned(series, AMG) == {"method": AMG, "n_planned": 9, "n_solved": 4}


@pytest.mark.parametrize("metric", [MetricId.SOLVE_S, MetricId.ONLINE_AMORTIZED_S])
def test_a_system_no_method_solved_stays_in_the_performance_denominator(
    metric: MetricId,
) -> None:
    a, b = PreconditionerName("a"), PreconditionerName("b")
    observations = synthetic_observations(
        [
            solved_row(a, "s0", 1, 1.0, online_seconds=1.5),
            unconverged_row(a, "s1", 2),
            solved_row(b, "s0", 1, 2.0, online_seconds=2.5),
            unconverged_row(b, "s1", 2),
        ]
    )

    series = performance_series(observations, metric)

    assert _planned(series, a) == {"method": a, "n_planned": 2, "n_solved": 1}
    assert _planned(series, b) == {"method": b, "n_planned": 2, "n_solved": 1}
    assert _fractions(series, a) == pytest.approx([0.5])
