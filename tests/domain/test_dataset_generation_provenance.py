"""Dataset generation provenance holds one realized row count per strategy, and states the total."""

from __future__ import annotations

import pytest

from neuralls.domain.presentation.provenance import (
    DatasetGenerationProvenance,
    DatasetPresentation,
    DatasetSourceProvenance,
    DerivedSeed,
    ExplicitSeed,
    StrategyProvenance,
)
from neuralls.domain.presentation.render import render_dataset
from neuralls.shared.scientific_description.catalog import (
    ITERATION_COUNT,
    KRYLOV_DIMENSION,
    SAMPLE_COUNT,
    SEED,
    make_fact,
)
from neuralls.shared.scientific_description.models import (
    ScientificDescription,
)
from neuralls.shared.scientific_description.policy import LEGEND_PROFILE, NotationPolicy
from neuralls.shared.system_scaling import GershgorinScaling
from neuralls.shared.types import GenerationStrategyKind

POLICY = NotationPolicy.default()


def _strategy(kind: GenerationStrategyKind, rows: int) -> StrategyProvenance:
    return StrategyProvenance(kind, rows=rows, parameters=(), seed=DerivedSeed())


def _generation(
    *strategies: StrategyProvenance, rows: int | None = None
) -> DatasetGenerationProvenance:
    total = sum(strategy.rows for strategy in strategies) if rows is None else rows
    return DatasetGenerationProvenance(
        strategies=strategies, generated_rows=total, scaling=GershgorinScaling(), root_seed=1
    )


def _dataset(*strategies: StrategyProvenance) -> DatasetPresentation:
    return DatasetPresentation(
        DatasetSourceProvenance(ScientificDescription("Spectral 3D field")),
        _generation(*strategies),
    )


def test_strategy_rows_must_add_up_to_the_dataset_rows() -> None:
    """Kills: a total that is stored independently of the per-strategy rows."""
    with pytest.raises(ValueError, match="sum to 7 but the dataset has 8"):
        _generation(_strategy(GenerationStrategyKind.NORMAL, 7), rows=8)


def test_a_strategy_kind_may_appear_once() -> None:
    with pytest.raises(ValueError, match="unique"):
        _generation(
            _strategy(GenerationStrategyKind.NORMAL, 3), _strategy(GenerationStrategyKind.NORMAL, 4)
        )


def test_a_strategy_must_have_produced_rows() -> None:
    """A strategy that wrote nothing is absent from the provenance, never recorded as 0 or -1."""
    for rows in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            _strategy(GenerationStrategyKind.NORMAL, rows)


def test_the_count_and_the_seed_cannot_be_stored_as_parameters() -> None:
    """Kills: storing N or the seed twice, where the copies could disagree."""
    for key in (SAMPLE_COUNT, SEED):
        with pytest.raises(ValueError, match="must not hold"):
            StrategyProvenance(
                GenerationStrategyKind.NORMAL,
                rows=3,
                parameters=(make_fact(key, 1),),
                seed=DerivedSeed(),
            )


def test_the_count_fact_is_derived_from_rows_after_the_leading_trajectory_cap() -> None:
    trace = StrategyProvenance(
        GenerationStrategyKind.CG_ERRORS,
        rows=5000,
        parameters=(make_fact(ITERATION_COUNT, 20),),
        seed=ExplicitSeed(4),
    )
    assert [fact.key for fact in trace.facts] == [ITERATION_COUNT, SAMPLE_COUNT, SEED]

    krylov = StrategyProvenance(
        GenerationStrategyKind.KRYLOV,
        rows=3,
        parameters=(make_fact(KRYLOV_DIMENSION, 2),),
        seed=DerivedSeed(),
    )
    assert [fact.key for fact in krylov.facts] == [KRYLOV_DIMENSION, SAMPLE_COUNT]
    assert next(f for f in krylov.facts if f.key == SAMPLE_COUNT).value == 3


def test_a_dataset_states_its_total_and_a_mixture_also_every_strategys_count() -> None:
    """Kills: presenting only per-strategy counts for a mixture."""
    datasets = (
        _dataset(_strategy(GenerationStrategyKind.NORMAL, 300)),
        _dataset(
            _strategy(GenerationStrategyKind.NORMAL, 300),
            _strategy(GenerationStrategyKind.NEUTRAL_ONES, 100),
        ),
    )
    assert [render_dataset(d, LEGEND_PROFILE, POLICY).text for d in datasets] == [
        "Spectral 3D field | Random Normal Solutions (N=300)",
        (
            "Spectral 3D field | Mixture (N=400) + Random Normal Solutions (N=300)"
            " + Ones Solutions (N=100)"
        ),
    ]
