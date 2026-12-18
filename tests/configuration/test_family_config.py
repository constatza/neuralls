"""Family config validation: member seed lists and family bounds are checked at load."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.family import FamilyConfigFile

type RawConfig = dict[str, Any]


@pytest.fixture
def valid_raw() -> RawConfig:
    """A valid elasticity family config as parsed TOML."""
    return {
        "family": {
            "kind": "plane_strain_discs",
            "side": 16,
            "discs": 2,
            "modulus_log10": [2.0, 3.0],
            "poisson_ratio": 0.3,
            "layout_seed": 7,
            "radius_frac": 0.05,
        },
        "members": {"construction_seeds": [0, 1], "held_out_seeds": [100]},
        "output": {"dir": "families/tiny"},
    }


def test_valid_config_parses(valid_raw: RawConfig) -> None:
    FamilyConfigFile.model_validate(valid_raw)


@pytest.mark.parametrize(
    ("table", "field", "value"),
    [
        ("members", "construction_seeds", []),
        ("members", "construction_seeds", [0, 0]),
        ("members", "held_out_seeds", [1]),
        ("members", "held_out_seeds", [-1]),
        ("family", "modulus_log10", [3.0, 2.0]),
        ("family", "poisson_ratio", 0.5),
        ("family", "radius_frac", 0.0),
        ("family", "side", 1),
        ("family", "kind", "unknown"),
    ],
)
def test_invalid_field_is_rejected(
    valid_raw: RawConfig, table: str, field: str, value: object
) -> None:
    valid_raw[table][field] = value

    with pytest.raises(ValidationError):
        FamilyConfigFile.model_validate(valid_raw)
