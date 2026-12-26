"""Count-based generation plans: which strategies they hold and how duplicates merge."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from neuralls.domain.generation.plan import (
    GenerationPlan,
    StrategySpec,
    canonicalize_strategy_name,
    plan_from_specs,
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


def test_duplicate_strategies_merge_their_counts_and_the_later_options_win() -> None:
    def merged(*specs: tuple[int, dict[str, object]]) -> tuple[int, Mapping[str, object]]:
        plan = plan_from_specs([StrategySpec("random", "random", n, opts) for n, opts in specs])
        (spec,) = plan.strategies.values()
        return spec.samples, spec.options

    assert merged((500, {"scale": 1.0, "seed": 42}), (300, {"scale": 2.0, "offset": 10})) == (
        800,
        {"scale": 2.0, "seed": 42, "offset": 10},
    )
    assert merged((-1, {}), (500, {})) == (-1, {})
    assert merged((0, {}), (300, {})) == (300, {})
