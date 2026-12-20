"""The legend names exactly the marks a figure drew, in a fixed order and with no counts."""

from __future__ import annotations

from collections.abc import Collection

import pytest

from neuralls.domain.benchmarking.uncertainty import BootstrapKind
from neuralls.platform.reporting.mark_legend import Mark, interval_mark, mark_handles


def _labels(marks: Collection[Mark]) -> list[str]:
    return [str(handle.get_label()) for handle in mark_handles(marks)]


@pytest.mark.parametrize(
    ("marks", "labels"),
    [
        (
            {Mark.SYSTEM_POINTS, Mark.QUANTILE_WHISKER, Mark.MEDIAN, Mark.IQR},
            ["IQR (q25-q75)", "median", "whiskers within q05-q95", "systems"],
        ),
        ({Mark.MEAN_BAR}, ["mean"]),
        (
            {Mark.SYSTEM_POINTS, interval_mark(BootstrapKind.MATRIX_CLUSTER), Mark.MEAN_BAR},
            ["mean", "95% matrix-cluster interval", "systems"],
        ),
        (
            {Mark.SYSTEM_POINTS, interval_mark(BootstrapKind.TWO_LEVEL), Mark.MEAN_BAR},
            ["mean", "95% two-level interval", "systems"],
        ),
        ({Mark.RATIO_BAR}, ["ratio of sums"]),
        (
            {Mark.MEDIAN_POINT, Mark.MEAN_POINT, Mark.MATRIX_CLUSTER_INTERVAL, Mark.SYSTEM_POINTS},
            ["95% matrix-cluster interval", "median", "mean", "systems"],
        ),
        (
            {Mark.MATRIX_MEAN_POINTS, Mark.MEDIAN, Mark.VIOLIN},
            ["median", "density of systems", "matrix means"],
        ),
        (set(), []),
    ],
    ids=[
        "box-over-points",
        "mean-bar-without-interval",
        "mean-bar-matrix-cluster-interval",
        "mean-bar-two-level-interval",
        "ratio-bar-is-no-mean",
        "convergence-factor-dot-and-diamond",
        "violin-with-matrix-means",
        "no-marks",
    ],
)
def test_the_legend_names_the_drawn_marks_in_a_fixed_order(
    marks: Collection[Mark], labels: list[str]
) -> None:
    assert _labels(marks) == labels
