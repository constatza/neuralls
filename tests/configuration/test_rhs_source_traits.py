"""RHS source models: the kind set is closed, and only generated kinds are scaled on their own."""

from __future__ import annotations

from neuralls.composition.comparison._linear_system import _rhs_is_generated
from neuralls.platform.config.models.comparison import RHS_SOURCE_MODEL_BY_KIND
from neuralls.shared.types import ComparisonRhsSourceKind


def test_every_kind_has_exactly_one_source_model() -> None:
    assert set(RHS_SOURCE_MODEL_BY_KIND) == set(ComparisonRhsSourceKind)


def test_normalization_treats_exactly_the_generated_kinds_as_independently_scaled() -> None:
    assert {kind for kind in ComparisonRhsSourceKind if _rhs_is_generated(kind)} == {
        ComparisonRhsSourceKind.GAUSSIAN,
        ComparisonRhsSourceKind.SINUSOIDAL,
    }
    assert _rhs_is_generated(None) is False
