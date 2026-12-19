"""Tests for generation strategy descriptions."""

from __future__ import annotations

import pytest

from neuralls.domain.generation.descriptions import describe_generation_result
from neuralls.shared.scientific_description.policy import LOG_PROFILE, NotationPolicy
from neuralls.shared.scientific_description.render import render


@pytest.mark.parametrize(
    ("strategy_name", "expected"),
    [
        ("gaussian_forward", "Gaussian Solutions (N=1000)"),
        ("random", "Random Normal Solutions (N=1000)"),
        ("normal", "Random Normal Solutions (N=1000)"),
    ],
    ids=["ordinary", "alias-random", "alias-normal"],
)
def test_describe_generation_result_names_the_canonical_strategy(
    strategy_name: str, expected: str
) -> None:
    """A strategy, or an alias of one, renders a name that says what it generates."""
    description = describe_generation_result(strategy_name, sample_count=1000)
    assert render(description, LOG_PROFILE, NotationPolicy.default()).text == expected


def test_describe_generation_result_rejects_unknown_strategy() -> None:
    """A strategy without a controlled name fails instead of echoing its identifier."""
    with pytest.raises(ValueError, match="Unsupported generation strategy"):
        describe_generation_result("future_strategy", sample_count=5)
