"""Legend rendering: values that round alike gain digits, wrapping breaks only at boundaries."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    StandaloneMethodPresentation,
)
from neuralls.domain.presentation.render import (
    IndistinguishableMethodsError,
    render_distinct_methods,
)
from neuralls.platform.reporting.figure_text import (
    Legend,
    method_legend,
    wrap_at_boundaries,
)
from neuralls.shared.scientific_description.catalog import DROP_TOLERANCE, make_fact
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import (
    LEGEND_PROFILE,
    NotationPolicy,
    RenderTarget,
)
from neuralls.shared.scientific_description.render import RenderedScientificDescription

PLAIN = NotationPolicy.default(RenderTarget.PLAIN)


def _ilut(tolerance: float) -> ConfiguredMethodPresentation:
    return StandaloneMethodPresentation(
        ScientificDescription("ILUT", facts=(make_fact(DROP_TOLERANCE, tolerance),))
    )


def test_values_that_round_alike_are_rendered_with_more_digits_until_distinct() -> None:
    methods = {"a": _ilut(0.0012), "b": _ilut(0.0014)}
    at_catalog_precision = {
        name: method_legend({name: method}, PLAIN).label(name) for name, method in methods.items()
    }
    assert at_catalog_precision["a"] == at_catalog_precision["b"]  # one digit: both 0.001

    legend = method_legend(methods, PLAIN)

    assert legend.label("a") == "ILUT (τ=0.0012)"
    assert legend.label("b") == "ILUT (τ=0.0014)"


def test_values_that_stay_identical_at_full_precision_are_rejected() -> None:
    with pytest.raises(IndistinguishableMethodsError):
        render_distinct_methods({"a": _ilut(0.5), "b": _ilut(0.5)}, LEGEND_PROFILE, PLAIN)


def test_wrapping_breaks_only_at_the_given_boundaries() -> None:
    drawn = RenderedScientificDescription("$a=1$, $b=2$, $c=3$", (7, 14))
    visible = RenderedScientificDescription("a=1, b=2, c=3", (5, 10))

    assert wrap_at_boundaries(drawn, visible, limit=7) == "$a=1$,\n$b=2$,\n$c=3$"
    assert wrap_at_boundaries(drawn, visible, limit=100) == drawn.text
    with pytest.raises(ValueError):
        wrap_at_boundaries(drawn, RenderedScientificDescription("a=1, b=2", (5,)), limit=3)


def test_a_short_legend_takes_one_column(legend_of: Callable[..., Legend]) -> None:
    assert legend_of("a", "b").columns == 1
