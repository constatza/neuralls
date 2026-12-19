"""Contract tests for the controlled scientific-fact catalog."""

from __future__ import annotations

import pytest

from neuralls.shared.scientific_description import catalog
from neuralls.shared.scientific_description.catalog import (
    FactDefinition,
    FactVisibility,
    is_compact_by_policy,
    make_fact,
)
from neuralls.shared.scientific_description.models import (
    FieldKey,
    IntegerFact,
    ScientificDescription,
    ScientificFact,
    TextFact,
    ValidatedLabel,
)
from neuralls.shared.scientific_description.policy import (
    LEGEND_PROFILE,
    NotationPolicy,
    RenderTarget,
)
from neuralls.shared.scientific_description.render import render, render_facts


@pytest.mark.parametrize(
    ("key", "plain", "mathtext"),
    [
        ("rank", "c", "c"),
        ("coarse_dimension", "c", "c"),
        ("iteration_count", "k", "k"),
        ("steps", "k", "k"),
        ("sample_count", "N", "N"),
        ("probe_distribution", "𝒟", "\\mathcal{D}"),
        ("candidate_count", "m", "m_c"),
    ],
)
def test_catalog_uses_the_paper_notation(key: str, plain: str, mathtext: str) -> None:
    """Exported legends use the POD-CG/POD-JP paper's symbols, so figures need no mapping."""
    definition = catalog.fact_definition(FieldKey(key))
    assert (definition.plain_symbol, definition.mathtext_symbol) == (plain, mathtext)


def _expected_value(definition: FactDefinition, *, plain: bool) -> str:
    """The spelling of the sample value used by the rendering tests, from the catalog alone."""
    if definition.categorical_formatter is not None:
        first = definition.categorical_formatter.values[0]
        return first.plain if plain else first.mathtext
    if definition.precision is None:
        return "2"
    return f"{1.25:.{definition.precision}g}"


def _sample_fact(definition: FactDefinition) -> ScientificFact:
    """One fact of ``definition`` built from the sample value `_expected_value` spells."""
    if definition.categorical_formatter is not None:
        return make_fact(definition.key, definition.categorical_formatter.values[0].raw)
    if definition.precision is not None:
        return make_fact(definition.key, 1.25)
    return make_fact(definition.key, 2)


def _rendered_definitions() -> list[FactDefinition]:
    """Definitions with a visible rendering; the architecture fact takes a validated label."""
    return [
        definition
        for definition in catalog.FACT_DEFINITIONS
        if definition.visibility_policy.value != "never"
        and definition.key != catalog.MODEL_ARCHITECTURE
    ]


@pytest.mark.parametrize(
    "target", [RenderTarget.PLAIN, RenderTarget.MATHTEXT], ids=["plain", "mathtext"]
)
def test_every_controlled_fact_renders_from_catalog_notation_not_its_field_name(
    target: RenderTarget,
) -> None:
    """Notation comes from the catalog's symbols, never from a Python identifier."""
    plain = target is RenderTarget.PLAIN
    for definition in _rendered_definitions():
        rendered = render_facts((_sample_fact(definition),), NotationPolicy.default(target))
        value = _expected_value(definition, plain=plain)
        expected = (
            f"{definition.plain_symbol}={value}"
            if plain
            else f"${definition.mathtext_symbol}={value}$"
        )
        assert rendered == expected


def test_unknown_fact_key_is_rejected() -> None:
    """Removing raw-key fallback must turn an unregistered key into an explicit error."""
    key = FieldKey("unregistered_scientific_parameter")
    fact = IntegerFact(key, 3)

    with pytest.raises(catalog.UnknownScientificFactError):
        catalog.fact_definition(key)
    with pytest.raises(catalog.UnknownScientificFactError):
        render_facts((fact,), NotationPolicy.default())


def test_unknown_categorical_value_is_rejected() -> None:
    """A category typo built around the factory must not leak its raw spelling into presentation."""
    fact = TextFact(catalog.METRIC, "unknown_metric")

    with pytest.raises(catalog.UnknownCategoricalValueError):
        render_facts((fact,), NotationPolicy.default())


def test_identity_only_fact_is_excluded_by_both_rendering_entry_points() -> None:
    """A NEVER-visible machine identity cannot leak through either public renderer."""
    fact = make_fact(catalog.ASSIGNMENT, 123)
    description = ScientificDescription(base_name="Neural", facts=(fact,))

    assert render(description, LEGEND_PROFILE, NotationPolicy.default()).text == "Neural"
    assert render_facts((fact,), NotationPolicy.default()) == ""


def test_uncontrolled_model_architecture_text_is_rejected_by_both_rendering_entry_points() -> None:
    """An arbitrary Python class name is not validated scientific presentation text."""
    fact = TextFact(catalog.MODEL_ARCHITECTURE, "unknown_python_class")
    description = ScientificDescription(base_name="Neural", facts=(fact,))

    with pytest.raises(ValueError, match="controlled formatter"):
        render(description, LEGEND_PROFILE, NotationPolicy.default())
    with pytest.raises(ValueError, match="controlled formatter"):
        render_facts((fact,), NotationPolicy.default())


@pytest.fixture
def full_bamg_description() -> ScientificDescription:
    """All configured BAMG algorithm facts from the approved display contract."""
    return ScientificDescription(
        base_name="BAMG",
        facts=(
            make_fact(catalog.MULTIGRID_LEVELS, 10),
            make_fact(catalog.RELAXATION_TEST_VECTORS, 8),
            make_fact(catalog.RELAXATION_SWEEPS, 4),
            make_fact(catalog.BOOTSTRAP_CYCLES, 2),
            make_fact(catalog.COMPATIBLE_RELAXATION_SWEEPS, 5),
            make_fact(catalog.COMPATIBLE_RELAXATION_TOLERANCE, 0.7),
            make_fact(catalog.ALGEBRAIC_DISTANCE_THRESHOLD, 0.5),
            make_fact(catalog.CALIBER, 4),
            make_fact(catalog.CALIBER_GROWTH_PENALTY, 1.5),
            make_fact(catalog.USE_LSR, "on"),
            make_fact(catalog.MAX_COARSE_DIMENSION, 10),
        ),
    )


def test_legacy_length_budget_keeps_every_bamg_fact_and_returns_layout_hints(
    full_bamg_description: ScientificDescription,
) -> None:
    """Restoring the old drop loop must fail by losing an algorithmic BAMG distinction."""
    rendered = render(full_bamg_description, LEGEND_PROFILE, NotationPolicy.default())

    assert rendered.text == (
        "BAMG (L=10, kᵣ=8, η=4, nᵦ=2, ν=5, δ=0.7, θₐd=0.5, q=4, γ=1.5, LSR=on, cₘₐₓ=10)"
    )
    assert len(rendered.preferred_wrap_boundaries) == len(full_bamg_description.facts) - 1
    assert all(
        rendered.text[index - 2 : index] == ", " for index in rendered.preferred_wrap_boundaries
    )


def test_display_text_fact_renders_validated_label_in_every_target() -> None:
    """A validated human-authored name renders without escaping or identifier text."""
    fact = make_fact(catalog.MODEL_ARCHITECTURE, ValidatedLabel("Graph Net"))

    assert render_facts((fact,), NotationPolicy.default(RenderTarget.PLAIN)) == "arch=Graph Net"
    assert (
        render_facts((fact,), NotationPolicy.default(RenderTarget.MATHTEXT))
        == "$\\mathrm{arch}=\\mathrm{Graph\\ Net}$"
    )


@pytest.mark.parametrize(
    ("visibility", "expected"),
    [
        (FactVisibility.ALWAYS, True),
        (FactVisibility.WHEN_NON_DEFAULT, True),
        (FactVisibility.WHEN_DISTINGUISHING, False),
        (FactVisibility.DETAILED_ONLY, False),
        (FactVisibility.NEVER, False),
    ],
)
def test_compact_by_policy_covers_every_visibility(
    visibility: FactVisibility, expected: bool
) -> None:
    assert is_compact_by_policy(visibility) is expected
