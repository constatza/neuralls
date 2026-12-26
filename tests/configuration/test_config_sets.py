"""A case that names shared right-hand-side and method sets, and the sets it may not name."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from neuralls.platform.config.context import ConfigContext, anchor
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.loaders.config_sets import (
    ConfigSetNotFoundError,
    RepeatedSetMethodError,
    RhsSetOverrideError,
)
from tests.comparison_support import VIRTUAL_CASE_PATH, VIRTUAL_HOME, virtual_settings

GAUSSIAN = {"rhs_source": {"kind": "gaussian"}, "seed": 1}
WAVE = {"rhs_source": {"kind": "sinusoidal", "omega": 2.0}}
JACOBI = {"name": "jacobi", "type": "jacobi"}
IC0 = {"name": "ic0", "type": "ic0"}
FILES: Mapping[str, Mapping[str, Any]] = {
    "datasets/ds.toml": {"id": "ds"},
    "rhs/two.toml": {"recipes": [GAUSSIAN, {"id": "wave", **WAVE}]},
    "rhs/named.toml": {"recipes": [{"id": "wave", **WAVE}]},
    "rhs/nested.toml": {"recipes": [GAUSSIAN, {"rhs_set": "rhs/two.toml", **WAVE}]},
    "rhs/empty.toml": {"recipes": []},
    "methods/one.toml": {"preconditioners": [JACOBI]},
    "methods/twice.toml": {"preconditioners": [IC0, IC0]},
    "methods/nested.toml": {"method_set": "methods/one.toml", "preconditioners": [IC0]},
}


@pytest.fixture
def ctx() -> ConfigContext:
    return ConfigContext(
        config_path=VIRTUAL_CASE_PATH, settings=virtual_settings(), home_dir=VIRTUAL_HOME
    )


@pytest.fixture
def parse(ctx: ConfigContext) -> Any:
    files = {anchor(name, ctx): table for name, table in FILES.items()}

    def read(path: Path) -> Mapping[str, Any]:
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    return lambda tables: parse_case_config(
        {"datasets": [{"path": "datasets/ds.toml"}], **tables}, ctx, read
    )


def test_a_set_stands_for_the_entries_it_holds_beside_the_cases_own(parse: Any) -> None:
    sweep = {"matrix_dataset": "ds", "selector": {"kind": "first_n", "n": 2}}
    own = {"id": "own", "matrix_dataset": "ds", **WAVE}

    assert parse(
        {
            "comparisons": [
                {"rhs_set": "rhs/two.toml", "matrix_dataset": "ds", "rhs_count": 4},
                own,
            ],
            "comparison_sweeps": [{"rhs_set": "rhs/named.toml", **sweep}],
            "comparison_baseline": {"method_set": "methods/one.toml", "preconditioners": [IC0]},
        }
    ) == parse(
        {
            "comparisons": [
                {"matrix_dataset": "ds", "rhs_count": 4, **GAUSSIAN},
                {"id": "wave", "matrix_dataset": "ds", "rhs_count": 4, **WAVE},
                own,
            ],
            "comparison_sweeps": [{"id_prefix": "wave", **sweep, **WAVE}],
            "comparison_baseline": {"preconditioners": [JACOBI, IC0]},
        }
    )


def _solving(**entry: object) -> dict[str, object]:
    return {"comparisons": [{"matrix_dataset": "ds", **entry}]}


@pytest.mark.parametrize(
    ("tables", "error_type", "set_file", "detail"),
    [
        (_solving(rhs_set="rhs/gone.toml"), ConfigSetNotFoundError, "rhs/gone.toml", {}),
        (
            {"comparison_baseline": {"method_set": "methods/gone.toml"}},
            ConfigSetNotFoundError,
            "methods/gone.toml",
            {},
        ),
        (
            _solving(rhs_set="rhs/two.toml", id="mine", seed=2),
            RhsSetOverrideError,
            "rhs/two.toml",
            {"keys": ("id", "seed")},
        ),
        (
            {
                "comparison_baseline": {
                    "method_set": "methods/one.toml",
                    "preconditioners": [IC0, JACOBI],
                }
            },
            RepeatedSetMethodError,
            "methods/one.toml",
            {"method": "jacobi"},
        ),
        (
            {"comparison_baseline": {"method_set": "methods/twice.toml"}},
            RepeatedSetMethodError,
            "methods/twice.toml",
            {"method": "ic0"},
        ),
    ],
)
def test_a_set_that_is_missing_or_overridden_is_refused_naming_case_and_set(
    parse: Any,
    ctx: ConfigContext,
    tables: dict[str, object],
    error_type: type[Exception],
    set_file: str,
    detail: dict[str, object],
) -> None:
    with pytest.raises(error_type) as error:
        parse(tables)

    assert vars(error.value) == {
        "case": VIRTUAL_CASE_PATH,
        "set_file": anchor(set_file, ctx),
        **detail,
    }


@pytest.mark.parametrize(
    ("tables", "refused"),
    [
        (_solving(rhs_set="rhs/nested.toml"), {"extra_forbidden"}),
        (_solving(rhs_set="rhs/empty.toml"), {"too_short"}),
        (
            {"comparison_baseline": {"method_set": "methods/nested.toml"}},
            {"extra_forbidden"},
        ),
    ],
)
def test_a_set_holds_entries_and_nothing_else(
    parse: Any, tables: dict[str, object], refused: set[str]
) -> None:
    with pytest.raises(ValidationError) as error:
        parse(tables)

    assert {item["type"] for item in error.value.errors()} == refused
