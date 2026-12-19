"""Tests for the pure scientific-description core."""

from __future__ import annotations

import pytest

from neuralls.shared.scientific_description.catalog import make_fact
from neuralls.shared.scientific_description.models import (
    DecimalFact,
    FieldKey,
    ScientificDescription,
)
from neuralls.shared.scientific_description.policy import (
    LEGEND_PROFILE,
    LOG_PROFILE,
    NotationPolicy,
    RenderProfile,
    RenderTarget,
    SymbolSpec,
)
from neuralls.shared.scientific_description.render import render, render_facts

ITERATION_COUNT = FieldKey("iteration_count")
SAMPLE_COUNT = FieldKey("sample_count")
PROBE_DISTRIBUTION = FieldKey("probe_distribution")


@pytest.fixture
def cg_residuals_description() -> ScientificDescription:
    """``CG Residuals`` with one always-visible algorithmic context fact."""
    return ScientificDescription(
        base_name="CG Residuals",
        facts=(
            make_fact(ITERATION_COUNT, 15),
            make_fact(SAMPLE_COUNT, 500),
        ),
        context_facts=(make_fact(PROBE_DISTRIBUTION, "rademacher"),),
    )


def test_field_key_rejects_non_snake_case() -> None:
    """A FieldKey must be a validated snake_case identifier."""
    with pytest.raises(ValueError):
        FieldKey("Not Snake Case")


@pytest.mark.parametrize(
    ("profile", "target", "expected"),
    [
        pytest.param(
            LOG_PROFILE,
            RenderTarget.PLAIN,
            "CG Residuals (k=15, N=500, 𝒟=Rad)",
            id="log-plain-default",
        ),
        pytest.param(
            LEGEND_PROFILE,
            RenderTarget.PLAIN,
            "CG Residuals (k=15, N=500, 𝒟=Rad)",
            id="legend-plain",
        ),
        pytest.param(
            LEGEND_PROFILE,
            RenderTarget.MATHTEXT,
            "CG Residuals ($k=15$, $N=500$, $\\mathcal{D}=\\mathrm{Rad}$)",
            id="legend-mathtext",
        ),
        pytest.param(
            LEGEND_PROFILE,
            RenderTarget.LATEX,
            "CG Residuals ($k=15$, $N=500$, $\\mathcal{D}=\\mathrm{Rad}$)",
            id="legend-latex",
        ),
    ],
)
def test_supports_all_render_targets(
    cg_residuals_description: ScientificDescription,
    profile: RenderProfile,
    target: RenderTarget,
    expected: str,
) -> None:
    """Plain, MathText, and LaTeX targets all render from the same facts."""
    rendered = render(cg_residuals_description, profile, NotationPolicy.default(target))
    assert rendered.text == expected


def test_symbol_override(cg_residuals_description: ScientificDescription) -> None:
    """A caller-supplied symbol table overrides the default plain symbol."""
    policy = NotationPolicy.default().with_overrides(
        {ITERATION_COUNT: SymbolSpec(plain="k_CG", math="k_{\\mathrm{CG}}")}
    )
    rendered = render(cg_residuals_description, LEGEND_PROFILE, policy)
    assert rendered.text == "CG Residuals (k_CG=15, N=500, 𝒟=Rad)"


_THRESHOLD = FieldKey("threshold")


@pytest.mark.parametrize(
    ("precision", "expected"),
    [({}, ("AMG (θ=0.256)", "θ=0.256")), ({_THRESHOLD: 2}, ("AMG (θ=0.26)", "θ=0.26"))],
    ids=["default", "two-significant-digits"],
)
def test_precision_override_rounds_in_both_entry_points(
    precision: dict[FieldKey, int], expected: tuple[str, str]
) -> None:
    """A per-key precision override changes the digits shown by ``render`` and ``render_facts``.

    The default spells 0.256 as ``0.256``; two significant digits round it to ``0.26``.
    """
    facts = (make_fact(_THRESHOLD, 0.256),)
    profile = RenderProfile(name="detailed", include_context=True, precision=precision)

    described = render(
        ScientificDescription(base_name="AMG", facts=facts), profile, NotationPolicy.default()
    )
    flat = render_facts(facts, NotationPolicy.default(), precision=precision)

    assert (described.text, flat) == expected


def test_render_facts_has_no_base_name_or_parens() -> None:
    """``render_facts`` joins facts flatly, for callers composing their own base name."""
    facts = (
        make_fact(ITERATION_COUNT, 15),
        make_fact(SAMPLE_COUNT, 500),
    )
    assert render_facts(facts, NotationPolicy.default()) == "k=15, N=500"


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_decimal_fact_rejects_non_finite_values(value: float) -> None:
    """A non-finite numerical fact cannot enter the semantic model."""
    with pytest.raises(ValueError, match="finite"):
        DecimalFact(ITERATION_COUNT, value)


def test_length_budget_is_measured_on_visible_width_not_markup() -> None:
    """`$\\theta=0.25$` is markup: the same facts must survive the same budget in every target."""
    key_a, key_b = FieldKey("threshold"), FieldKey("damping")
    description = ScientificDescription(
        base_name="AMG",
        facts=(
            make_fact(key_a, 0.25),
            make_fact(key_b, 0.67),
        ),
    )
    plain = NotationPolicy.default(RenderTarget.PLAIN)
    mathtext = NotationPolicy.default(RenderTarget.MATHTEXT)
    visible_width = len(render(description, RenderProfile("p", False), plain).text)
    profile = RenderProfile(name="tight", include_context=False, max_length=visible_width)

    plain_rendered = render(description, profile, plain)
    mathtext_rendered = render(description, profile, mathtext)
    assert plain_rendered.text == "AMG (θ=0.25, ω=0.67)"
    assert mathtext_rendered.text == r"AMG ($\theta=0.25$, $\omega=0.67$)"
    assert plain_rendered.preferred_wrap_boundaries == ()
    assert mathtext_rendered.preferred_wrap_boundaries == ()
