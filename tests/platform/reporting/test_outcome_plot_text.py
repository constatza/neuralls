"""Legend wording and curve geometry of the group outcome plots, as pure functions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from neuralls.domain.benchmarking.profiles import ProfileSeries
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.reporting import profile_plots
from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.group_style import GroupStyle
from neuralls.platform.reporting.paired_plots import (
    FAILED_AXIS_MARGIN,
    PairedLogAxes,
    paired_log_axes,
    speed_ratio_legend,
)
from neuralls.platform.reporting.profile_plots import (
    excluded_zero_best_note,
    profile_step_curve,
)
from neuralls.platform.reporting.workload_bars import (
    BarSegment,
    WorkloadTotal,
    workload_bar_label,
    workload_segments,
)

M = FAILED_AXIS_MARGIN


@pytest.fixture
def profile_series() -> ProfileSeries:
    return ProfileSeries(pl.DataFrame(), pl.DataFrame(), 0)


@pytest.fixture
def profile_style(group_style_of: Callable[..., GroupStyle]) -> GroupStyle:
    return group_style_of("amg")


@pytest.fixture
def profile_target() -> FigureTarget:
    return FigureTarget(Path("unused"), "profile")


def test_performance_profile_axis_names_its_timing_metric(
    profile_series: ProfileSeries,
    profile_style: GroupStyle,
    profile_target: FigureTarget,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels: list[str] = []

    def record(*args: object, xlabel: str, **kwargs: object) -> FigureTarget:
        labels.append(xlabel)
        return profile_target

    monkeypatch.setattr(profile_plots, "_step_profile_figure", record)
    for metric in (MetricId.SOLVE_S, MetricId.ONLINE_S, MetricId.ONLINE_AMORTIZED_S):
        profile_plots.plot_performance_profile(
            profile_series, metric=metric, style=profile_style, target=profile_target
        )

    assert labels == [
        r"Solve-only time relative to the best method, $\tau$",
        r"Online time per pair relative to the best method, $\tau$",
        r"Amortized online time per pair relative to the best method, $\tau$",
    ]


def test_speed_ratio_legend_states_the_median_and_interval_it_has() -> None:
    assert [
        speed_ratio_legend("AMG", median=1.234, ci=(0.98, 1.5)),
        speed_ratio_legend("AMG", median=2.0, ci=None),
        speed_ratio_legend("AMG", median=None, ci=None),
    ] == ["AMG: median 1.23 [0.98, 1.50]", "AMG: median 2.00", "AMG: no paired ratio"]


def test_excluded_zero_best_note_appears_only_when_systems_were_excluded() -> None:
    assert {n: excluded_zero_best_note(n) for n in (0, 1, 3)} == {
        0: None,
        1: "1 system excluded: best value is 0",
        3: "3 systems excluded: best value is 0",
    }


def test_profile_step_curve_rises_from_zero_and_extends_its_plateau_to_the_shared_end() -> None:
    def curve(x: list[float], y: list[float]) -> tuple[list[float], list[float]]:
        xs, ys = profile_step_curve(np.array(x), np.array(y), x_min=1.0, x_max=10.0)
        return xs.tolist(), ys.tolist()

    assert [curve([2.0, 3.0], [1 / 4, 2 / 4]), curve([], [])] == [
        ([2.0, 2.0, 3.0, 10.0], [0.0, 0.25, 0.5, 0.5]),
        ([1.0, 10.0], [0.0, 0.0]),
    ]


def test_a_workload_bar_stacks_the_table_columns_that_sum_to_its_total() -> None:
    assert {total: workload_segments(total) for total in WorkloadTotal} == {
        WorkloadTotal.SOLVE: (BarSegment.CONVERGED, BarSegment.FAILED),
        WorkloadTotal.ONLINE: (BarSegment.SETUP, BarSegment.CONVERGED, BarSegment.FAILED),
        WorkloadTotal.ONLINE_AMORTIZED: (
            BarSegment.SETUP_AMORTIZED,
            BarSegment.CONVERGED,
            BarSegment.FAILED,
        ),
    }


def test_a_workload_bar_label_counts_converged_and_short_attempts_of_the_planned_rhs() -> None:
    assert [
        workload_bar_label(n_converged=c, n_attempted=a, n_planned=p)
        for c, a, p in ((3, 4, 4), (1, 2, 4), (0, 0, 4))
    ] == ["3/4 converged", "1/4 converged, 2/4 attempted", "0/4 converged, 0/4 attempted"]


def test_paired_log_axes_span_the_positive_times_and_put_failures_on_the_upper_edge() -> None:
    assert [paired_log_axes(times) for times in ([0.5, 2.0, 8.0], [0.0, 2.0], [0.0])] == [
        PairedLogAxes(low=0.5 / M, high=8.0 * M, edge=8.0 * M),
        PairedLogAxes(low=2.0 / M, high=2.0 * M, edge=2.0 * M),
        None,
    ]
