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
