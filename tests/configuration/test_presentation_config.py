"""Tests for ``ScientificLabelsConfig``."""

from __future__ import annotations

from neuralls.platform.config.models.presentation import ScientificLabelsConfig
from neuralls.shared.scientific_description.models import FieldKey


def test_symbol_override_from_toml_shape() -> None:
    """A ``[scientific_labels.symbols.sample_count]`` table overrides one symbol."""
    config = ScientificLabelsConfig.model_validate(
        {
            "rendering": "plain",
            "symbols": {"sample_count": {"plain": "N_train", "math": "N_{\\mathrm{train}}"}},
        }
    )
    symbol = config.notation_policy().symbol_for(FieldKey("sample_count"))
    assert symbol.plain == "N_train"
    assert symbol.math == "N_{\\mathrm{train}}"
    assert config.notation_policy().symbol_for(FieldKey("iteration_count")).plain == "k"
