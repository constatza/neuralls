"""Every registered strategy config is described, or explicitly described as parameterless."""

from __future__ import annotations

from importlib import import_module

import pytest

from neuralls.domain.generation.runner import registered_config_type, registered_strategy_names
from neuralls.shared.fact_binding import describe_model

import_module("neuralls.domain.generation.strategies")  # registers every strategy

_REQUIRED_FIELDS: dict[str, dict[str, object]] = {
    "residuals": {"stop": 5},
    "cg_errors": {"stop": 5},
    "jacobi_probes": {"stop": 5},
    "rhs_archive": {"rhs_glob": "rhs/*.npy"},
    "scaled_solutions": {"solutions_glob": "x/*.npy"},
    "solution_archive": {"solutions_glob": "x/*.npy"},
    "sparse_rhs": {"indices": [0], "values": [1.0]},
    "validated_archive": {"solutions_glob": "x/*.npy", "rhs_glob": "rhs/*.npy"},
}
_PARAMETERLESS = frozenset({"neutral_ones", "solution_archive"})


@pytest.mark.parametrize("name", registered_strategy_names())
def test_every_registered_strategy_config_is_described(name: str) -> None:
    config = registered_config_type(name).model_validate(
        {"samples": 3, **_REQUIRED_FIELDS.get(name, {})}
    )

    facts = describe_model(config)

    assert (facts == ()) is (name in _PARAMETERLESS)
