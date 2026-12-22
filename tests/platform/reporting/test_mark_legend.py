"""The legend names exactly the marks a figure drew, in a fixed order and with no counts."""

from __future__ import annotations

from collections.abc import Collection

from neuralls.domain.benchmarking.uncertainty import BootstrapKind
from neuralls.platform.reporting.mark_legend import Mark, interval_mark, mark_handles


def _labels(marks: Collection[Mark]) -> list[str]:
    return [str(handle.get_label()) for handle in mark_handles(marks)]


_LEGENDS: tuple[tuple[Collection[Mark], list[str]], ...] = (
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
)
"""Drawn marks beside their legend: box over points, mean bars with and without an interval,
a ratio bar (no mean), the convergence-factor dot and diamond, a violin, and no marks."""


def test_the_legend_names_the_drawn_marks_in_a_fixed_order() -> None:
    assert [_labels(marks) for marks, _ in _LEGENDS] == [labels for _, labels in _LEGENDS]
