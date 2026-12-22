"""Test count-based generation plan parsing."""

from __future__ import annotations

from typing import Any

import pytest

from neuralls.domain.generation.plan import (
    GenerationPlan,
    StrategySpec,
    canonicalize_strategy_name,
    parse_generation_plan,
)


def _spec(name: str, samples: int) -> StrategySpec:
    return StrategySpec(name, name, samples, {})


def test_canonicalize_strategy_name() -> None:
    raw = (
        "rhs-archive",
        "RHS_ARCHIVE",
        "rhs_bank",
        "rhs_repository",
        "solution_bank",
        "solution_repository",
        "random",
        "krylov",
    )
    assert {name: canonicalize_strategy_name(name) for name in raw} == {
        "rhs-archive": "rhs_archive",
        "RHS_ARCHIVE": "rhs_archive",
        "rhs_bank": "rhs_archive",
        "rhs_repository": "rhs_archive",
        "solution_bank": "solution_archive",
        "solution_repository": "solution_archive",
        "random": "random",
        "krylov": "krylov",
    }


def test_strategy_spec_accepts_positive_all_and_skip_counts_only() -> None:
    assert [StrategySpec("random", "random", n, {}).samples for n in (1000, -1, 0)] == [1000, -1, 0]
    with pytest.raises(ValueError):
        StrategySpec("random", "random", -5, {})


def test_plan_rejects_no_contributing_strategy() -> None:
    for strategies in ({}, {"random": _spec("random", 0), "krylov": _spec("krylov", 0)}):
        with pytest.raises(ValueError):
            GenerationPlan(strategies=strategies)


@pytest.mark.parametrize(
    ("strategies", "rhs_archive", "solution_archive", "synthetic"),
    [
        pytest.param(
            [_spec("random", 100), _spec("rhs_archive", 50), _spec("solution_archive", 50)],
            _spec("rhs_archive", 50),
            _spec("solution_archive", 50),
            {"random"},
            id="synthetic-excludes-both-archives",
        ),
    ],
)
def test_plan_separates_archive_and_synthetic_strategies(
    strategies: list[StrategySpec],
    rhs_archive: StrategySpec | None,
    solution_archive: StrategySpec | None,
    synthetic: set[str],
) -> None:
    plan = GenerationPlan(strategies={spec.raw_name: spec for spec in strategies})

    assert plan.rhs_archive == rhs_archive
    assert plan.solution_archive == solution_archive
    assert set(plan.synthetic) == synthetic


def test_parse_rejects_invalid_config() -> None:
    invalid: list[dict[str, Any]] = [
        {"strategy": ["not_a_table"]},
        {"strategy": [{"name": "random", "samples": "many"}]},
    ]
    for config in invalid:
        with pytest.raises(ValueError):
            parse_generation_plan(config)


def test_parse_sums_duplicates_lets_all_win_and_resolves_aliases() -> None:
    entries: dict[str, list[dict[str, Any]]] = {
        "duplicates-sum": [{"name": "random", "samples": 500}, {"name": "random", "samples": 300}],
        "duplicate-all-wins": [
            {"name": "solution_archive", "samples": -1, "solutions_glob": "a/*.txt"},
            {"name": "solution_archive", "samples": 500, "solutions_glob": "b/*.txt"},
        ],
        "duplicate-zero-uses-the-other": [
            {"name": "random", "samples": 0},
            {"name": "random", "samples": 300},
        ],
        "legacy-alias": [{"name": "rhs-bank", "samples": 100}],
    }

    def counts(strategy: list[dict[str, Any]]) -> dict[str, int]:
        plan = parse_generation_plan({"strategy": strategy})
        return {name: spec.samples for name, spec in plan.strategies.items()}

    assert {case: counts(strategy) for case, strategy in entries.items()} == {
        "duplicates-sum": {"random": 800},
        "duplicate-all-wins": {"solution_archive": -1},
        "duplicate-zero-uses-the-other": {"random": 300},
        "legacy-alias": {"rhs_archive": 100},
    }


def test_parse_extracts_options_and_merges_duplicates_with_the_later_value_winning() -> None:
    plan = parse_generation_plan(
        {
            "strategy": [
                {"name": "residuals", "samples": 10, "cg_iters": 50, "solutions_glob": "p/*.txt"},
                {"name": "random", "samples": 500, "scale": 1.0, "seed": 42},
                {"name": "random", "samples": 300, "scale": 2.0, "offset": 10},
            ]
        }
    )

    assert {name: spec.options for name, spec in plan.strategies.items()} == {
        "residuals": {"cg_iters": 50, "solutions_glob": "p/*.txt"},
        "random": {"scale": 2.0, "seed": 42, "offset": 10},
    }
