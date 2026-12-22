"""Matrix-clustered uncertainty intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from neuralls.domain.benchmarking.uncertainty import (
    MIN_INTERVAL_MATRICES,
    BootstrapKind,
    ClusterBootstrap,
    ClusterStatistic,
    TimedCluster,
    TimedEvent,
    TooFewMatrices,
    cluster_bootstrap,
    matrix_cluster_interval,
    two_level_interval,
)
from neuralls.domain.solver.models.statistics import Interval
from neuralls.shared.constants import BOOTSTRAP_RESAMPLES, CONFIDENCE_LEVEL
from neuralls.shared.timing import TimingStatistic
from neuralls.shared.types import MatrixId

SEED = 187


def _independent_rhs_interval(values: tuple[float, ...]) -> tuple[float, float]:
    """Hand-written row bootstrap used only to prove clustering changes the answer."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(values), size=(BOOTSTRAP_RESAMPLES, len(values)))
    estimates = np.median(np.asarray(values)[picks], axis=1)
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    low, high = np.quantile(estimates, (tail, 1.0 - tail))
    return float(low), float(high)


FIVE_MATRICES = {
    MatrixId(10): (1.0, 2.0, 3.0),
    MatrixId(20): (100.0,),
    MatrixId(30): (5.0,),
    MatrixId(40): (6.0,),
    MatrixId(50): (7.0,),
}


def test_matrix_cluster_interval_is_seeded_and_differs_from_independent_rhs_resampling() -> None:
    clustered = matrix_cluster_interval(FIVE_MATRICES, ClusterStatistic.MEDIAN, seed=SEED)
    independent = _independent_rhs_interval(tuple(v for c in FIVE_MATRICES.values() for v in c))

    assert clustered is not None
    assert (clustered.low, clustered.high) != independent
    assert clustered == matrix_cluster_interval(FIVE_MATRICES, ClusterStatistic.MEDIAN, seed=SEED)


def test_matrix_cluster_interval_is_none_below_the_minimum_matrices() -> None:
    too_few = dict(list(FIVE_MATRICES.items())[: MIN_INTERVAL_MATRICES - 1])

    assert matrix_cluster_interval(too_few, ClusterStatistic.MEDIAN, seed=SEED) is None


UNBALANCED = {
    MatrixId(10): (1.0, 2.0, 3.0),
    **{MatrixId(matrix): (10.0,) for matrix in (20, 30, 40, 50)},
}


def _picks(selection: tuple[int, ...]) -> np.ndarray:
    return np.tile(np.asarray(selection), (BOOTSTRAP_RESAMPLES, 1))


class _FixedPicks:
    """Generator stub that makes every resample draw the same clusters."""

    def __init__(self, selection: tuple[int, ...]) -> None:
        self._selection = selection

    def integers(self, low, high=None, size=None):
        del low, high, size
        return _picks(self._selection)


def test_each_statistic_is_recomputed_on_the_drawn_clusters(monkeypatch) -> None:
    # Every resample draws cluster 0 twice and a single-value one thrice.
    monkeypatch.setattr(np.random, "default_rng", lambda seed: _FixedPicks((0, 0, 1, 1, 1)))

    def point(statistic: ClusterStatistic) -> float:
        """The interval of identical resamples is the one point they all estimate."""
        interval = matrix_cluster_interval(UNBALANCED, statistic, seed=SEED)
        assert interval is not None
        assert interval.low == interval.high
        return interval.low

    assert {statistic: point(statistic) for statistic in ClusterStatistic} == pytest.approx(
        {
            # sums (6, 6, 10, 10, 10) over counts (3, 3, 1, 1, 1)
            ClusterStatistic.MEAN_OVER_SYSTEMS: 42.0 / 9.0,
            # cluster means (2, 2, 10, 10, 10), every drawn matrix weighs the same
            ClusterStatistic.MEAN_OVER_MATRICES: 34.0 / 5.0,
            # pooled values 1, 2, 3, 1, 2, 3, 10, 10, 10
            ClusterStatistic.MEDIAN: 3.0,
        }
    )


def test_every_statistic_brackets_its_values_and_degenerates_on_equal_ones() -> None:
    equal = {MatrixId(matrix): (4.0, 4.0) for matrix in range(MIN_INTERVAL_MATRICES)}
    for statistic in ClusterStatistic:
        spread = matrix_cluster_interval(UNBALANCED, statistic, seed=SEED)
        degenerate = matrix_cluster_interval(equal, statistic, seed=SEED)

        assert spread is not None
        assert 1.0 <= spread.low <= spread.high <= 10.0
        assert degenerate is not None
        assert (degenerate.low, degenerate.high, degenerate.confidence) == (
            4.0,
            4.0,
            CONFIDENCE_LEVEL,
        )
        with pytest.raises(ValueError, match="at least one"):
            matrix_cluster_interval({**FIVE_MATRICES, MatrixId(60): ()}, statistic, seed=SEED)


def test_cluster_bootstrap_needs_the_minimum_number_of_matrices() -> None:
    assert cluster_bootstrap(1, BootstrapKind.TWO_LEVEL) == TooFewMatrices(1)
    assert cluster_bootstrap(MIN_INTERVAL_MATRICES, BootstrapKind.TWO_LEVEL) == ClusterBootstrap(
        kind=BootstrapKind.TWO_LEVEL, matrices=MIN_INTERVAL_MATRICES
    )


_TWO_LEVEL = BootstrapKind.TWO_LEVEL


def test_an_interval_record_outside_its_range_is_rejected() -> None:
    builds: list[Callable[[], object]] = [
        lambda: TooFewMatrices(MIN_INTERVAL_MATRICES),
        lambda: ClusterBootstrap(_TWO_LEVEL, matrices=1),
        lambda: ClusterBootstrap(_TWO_LEVEL, matrices=MIN_INTERVAL_MATRICES, level=1.0),
    ]
    for build in builds:
        with pytest.raises(ValueError):
            build()


def _timed(values: tuple[float, ...], spread: float, timing: TimingStatistic) -> TimedCluster:
    """One matrix whose values are each one solve timed three times around its value."""
    events = tuple(
        TimedEvent((value * (1.0 - spread), value, value * (1.0 + spread)), timing)
        for value in values
    )
    return TimedCluster(events, lambda times: times)


def _two_level(spread: float, timing: TimingStatistic, statistic: ClusterStatistic) -> Interval:
    interval = two_level_interval(
        {matrix: _timed(values, spread, timing) for matrix, values in UNBALANCED.items()},
        statistic,
        seed=SEED,
    )
    assert interval is not None
    return interval


def _check_two_level(timing: TimingStatistic, statistic: ClusterStatistic, spread: float) -> None:
    reduced = {
        matrix: tuple(
            timing.reduce((value * (1.0 - spread), value, value * (1.0 + spread)))
            for value in values
        )
        for matrix, values in UNBALANCED.items()
    }
    one_level = matrix_cluster_interval(reduced, statistic, seed=SEED)
    two_level = _two_level(spread, timing, statistic)

    assert one_level is not None
    if spread == 0.0:
        assert (two_level.low, two_level.high) == pytest.approx((one_level.low, one_level.high))
        return
    assert two_level.high - two_level.low > one_level.high - one_level.low
    median_reduced = _two_level(spread, TimingStatistic.MEDIAN, statistic)
    assert (two_level == median_reduced) is (timing is TimingStatistic.MEDIAN)


@pytest.mark.parametrize("spread", [0.0, 0.5], ids=["no repeat spread", "repeat spread"])
def test_the_two_level_interval_adds_the_timing_repeats_to_the_matrix_one(spread: float) -> None:
    """The repeats are reduced by the events' own statistic, so the interval is of that point."""
    for timing in TimingStatistic:
        for statistic in ClusterStatistic:
            _check_two_level(timing, statistic, spread)
