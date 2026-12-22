"""Every registered strategy config is described, or explicitly described as parameterless."""

from __future__ import annotations

from importlib import import_module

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


def test_every_registered_strategy_config_is_described() -> None:
    def described(name: str) -> bool:
        config = registered_config_type(name).model_validate(
            {"samples": 3, **_REQUIRED_FIELDS.get(name, {})}
        )
        return describe_model(config) != ()

    assert {name: described(name) for name in registered_strategy_names()} == {
        name: name not in _PARAMETERLESS for name in registered_strategy_names()
    }
