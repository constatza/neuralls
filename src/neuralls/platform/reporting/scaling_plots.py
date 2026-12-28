"""Draws a scaling figure: each method's line against the system size on log-log axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, assert_never

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import NullFormatter

from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.figure_sizing import LINE_PLOT_SIZE_IN
from neuralls.platform.reporting.figure_style import REFERENCE_LINE_WIDTH
from neuralls.platform.reporting.figure_text import Legend, draw_legend
from neuralls.platform.reporting.figure_writer import finish_group_figure, use_headless_backend
from neuralls.platform.reporting.scaling_panels import (
    SIZE_AXIS_LABEL,
    LineMark,
    MarkPopulation,
    NoReferenceLine,
    PanelReference,
    ReferenceLine,
    ScalingLine,
    ScalingPanel,
)
from neuralls.platform.reporting.series_style import resolve_styles

_REFERENCE_COLOR: Final = "0.35"
"""Grey of a reference line, apart from every series colour."""

_REFERENCE_LINESTYLE: Final = (0, (1, 3))
"""Sparse dots, a pattern no series line is given."""

_NO_LINE: Final = "none"
"""Matplotlib's linestyle of markers alone, and its face colour of a hollow marker."""


def series_key(series: int) -> str:
    """The key of series ``series`` in a scaling figure's legend."""
    return str(series)


def draw_scaling_figure(
    target: FigureTarget, panels: Sequence[ScalingPanel], legend: Legend, *, title: str
) -> None:
    """Write the figure of ``panels`` at ``target``, one log-log panel each, side by side.

    Every method keeps one colour, marker and linestyle across the panels. A method whose
    value at some size is over only part of that size's planned systems is drawn as markers
    alone, hollow at those sizes. The figure carries no title: its card keeps ``title``.

    Args:
        target: Where the figure's files go.
        panels: What each panel draws.
        legend: The label of every series, keyed by `series_key`.
        title: The figure's editorial title, which only its card shows.
    """
    use_headless_backend()
    keys = sorted({series_key(line.series) for panel in panels for line in panel.lines}, key=int)
    styles = resolve_styles({key: key for key in keys}, None)
    fig, axes = plt.subplots(1, len(panels), figsize=LINE_PLOT_SIZE_IN, squeeze=False)
    for ax, panel in zip(axes[0], panels, strict=True):
        for line in panel.lines:
            key = series_key(line.series)
            style = dict(styles[key])
            scale = style.pop("markersize_scale")
            for position, (marks, overrides) in enumerate(_segments(line)):
                ax.plot(
                    [mark.n_dofs for mark in marks],
                    [mark.value for mark in marks],
                    # One legend entry a method: its first segment carries the label.
                    label=legend.label(key) if position == 0 else None,
                    markersize=plt.rcParams["lines.markersize"] * scale,
                    **{**style, **overrides},
                )
        _draw_reference(ax, panel.reference)
        ax.set_xscale("log")
        ax.set_yscale("log")
        sizes = sorted({mark.n_dofs for line in panel.lines for mark in line.marks})
        if sizes:
            # A few sizes within a decade or two: a tick at each measured size, and no minor
            # labels, which would run into them.
            ax.set_xticks(sizes)
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(SIZE_AXIS_LABEL)
        ax.set_ylabel(panel.ylabel)
        ax.grid(True, which="both", alpha=0.3)
    # The series are the same in every panel, so one legend names them: on the first panel
    # that draws a line, since a panel without one has nothing to name.
    for ax in [ax for ax, panel in zip(axes[0], panels, strict=True) if panel.lines][:1]:
        draw_legend(ax, legend)
    finish_group_figure(
        fig,
        axes[0][0],
        title=title,
        subtitle=None,
        show_titles=False,
        target=target,
        show=False,
        saved_message="Saved scaling figure to",
    )


def _segments(line: ScalingLine) -> tuple[tuple[tuple[LineMark, ...], Mapping[str, str]], ...]:
    """What is plotted of ``line``, each part with the style it overrides.

    Joined where its marks are one series; else markers alone, hollow first, then filled.
    """
    if line.is_one_population:
        return ((line.marks, {}),)
    return (
        (
            line.marks_of(MarkPopulation.INCOMPLETE),
            {"linestyle": _NO_LINE, "markerfacecolor": _NO_LINE},
        ),
        (line.marks_of(MarkPopulation.COMPLETE), {"linestyle": _NO_LINE}),
    )


def _draw_reference(ax: Axes, reference: PanelReference) -> None:
    match reference:
        case NoReferenceLine():
            pass
        case ReferenceLine(exponent=exponent, sizes=sizes, values=values):
            ax.plot(
                sizes,
                values,
                color=_REFERENCE_COLOR,
                linestyle=_REFERENCE_LINESTYLE,
                linewidth=REFERENCE_LINE_WIDTH,
                label=_order_label(exponent),
            )
        case unreachable:
            assert_never(unreachable)


def _order_label(exponent: float) -> str:
    """The legend text of a power-law reference: $O(n)$, or $O(n^p)$ for another exponent."""
    return "$O(n)$" if exponent == 1.0 else rf"$O(n^{{{exponent:g}}})$"
