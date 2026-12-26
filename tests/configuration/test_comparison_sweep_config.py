"""Case-config parsing of the `[[comparison_sweeps]]` table."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    ComparisonSweepEntry,
    FirstNSelector,
)


def _raw_case_config(**sweep_overrides: object) -> dict[str, object]:
    sweep: dict[str, object] = {
        "matrix_dataset": "solutions",
        "rhs_source": {"kind": "gaussian"},
        "selector": {"kind": "first_n", "n": 2},
        "id_prefix": "sweep",
    }
    sweep.update(sweep_overrides)
    return {
        "datasets": [{"id": "solutions", "source": DatasetFile(Path("datasets/solutions.toml"))}],
        "comparison_sweeps": [sweep],
    }


def test_case_config_parses_comparison_sweeps_table() -> None:
    cfg = CaseConfig.model_validate(_raw_case_config())

    assert len(cfg.comparison_sweeps) == 1
    entry = cfg.comparison_sweeps[0]
    assert isinstance(entry, ComparisonSweepEntry)
    assert entry.matrix_dataset == "solutions"
    assert entry.id_prefix == "sweep"
    assert isinstance(entry.selector, FirstNSelector)
    assert entry.selector.n == 2


def test_comparison_sweep_rejects_selectors_that_are_not_a_count_or_ratio() -> None:
    def accepted(selector: dict[str, object]) -> bool:
        try:
            CaseConfig.model_validate(_raw_case_config(selector=selector))
        except ValidationError:
            return False
        return True

    selectors = [
        {"kind": "all"},
        {"kind": "subset", "positions": [0, 1]},
        {"kind": "fraction", "p": 1.5, "seed": 0},
        {"kind": "fraction", "p": 0.0, "seed": 0},
        {"kind": "fraction", "p": 1.0, "seed": 0},
    ]

    assert [accepted(selector) for selector in selectors] == [False, False, False, False, True]


def test_a_source_of_one_fixed_vector_takes_one_draw() -> None:
    def accepted(kind: str, rhs_count: int) -> bool:
        params = {"path": "/raw/rhs.txt", "row_kind": "standard"} if kind == "raw_rhs" else {}
        try:
            CaseConfig.model_validate(
                _raw_case_config(rhs_source={"kind": kind, **params}, rhs_count=rhs_count)
            )
        except ValidationError:
            return False
        return True

    draws = [("raw_rhs", 1), ("raw_rhs", 2), ("gaussian", 2)]

    assert [accepted(kind, count) for kind, count in draws] == [True, False, True]
