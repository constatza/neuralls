"""Fact-key uniqueness, compact-fact ordering, and typed identity in presentation carriers."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from neuralls.domain.presentation.methods import (
    MissingMethodPresentationError,
    PreparedComparisonPresentation,
    PreparedMethodPresentation,
    StandaloneMethodPresentation,
    SystemRealization,
)
from neuralls.domain.presentation.provenance import (
    DerivedSeed,
    StrategyProvenance,
)
from neuralls.domain.solver.models.group_presentation import GroupMethodPresentation
from neuralls.shared.scientific_description.catalog import (
    COARSE_DIMENSION,
    ITERATION_COUNT,
    MULTIGRID_LEVELS,
    THRESHOLD,
    make_fact,
)
from neuralls.shared.scientific_description.models import (
    DuplicateFactKeyError,
    ScientificDescription,
    ScientificFact,
)
from neuralls.shared.types import GenerationStrategyKind, MatrixId, PreconditionerName, SystemId

LEVELS = make_fact(MULTIGRID_LEVELS, 3)
THETA = make_fact(THRESHOLD, 0.05)
ALPHA = make_fact(ITERATION_COUNT, 7)


@pytest.fixture
def amg() -> StandaloneMethodPresentation:
    """A method configured with levels, then threshold."""
    return StandaloneMethodPresentation(ScientificDescription("AMG", facts=(LEVELS, THETA)))


def _prepared(
    configured: StandaloneMethodPresentation, compact: tuple[ScientificFact, ...]
) -> PreparedMethodPresentation:
    return PreparedMethodPresentation(PreconditionerName("amg"), configured, compact)


def test_compact_facts_may_be_an_ordered_subsequence(amg: StandaloneMethodPresentation) -> None:
    assert _prepared(amg, (THETA,)).compact_facts == (THETA,)
    assert _prepared(amg, (LEVELS, THETA)).compact_facts == (LEVELS, THETA)
    assert _prepared(amg, ()).compact_facts == ()


def test_compact_facts_outside_the_configured_sequence_are_rejected(
    amg: StandaloneMethodPresentation,
) -> None:
    rejected: tuple[tuple[tuple[ScientificFact, ...], type[Exception]], ...] = (
        ((THETA, LEVELS), ValueError),
        ((ALPHA,), ValueError),
        ((make_fact(MULTIGRID_LEVELS, 4),), ValueError),
        ((LEVELS, LEVELS), DuplicateFactKeyError),
    )
    for compact, error in rejected:
        with pytest.raises(error):
            _prepared(amg, compact)


def test_presentation_carriers_reject_a_repeated_fact_key(
    amg: StandaloneMethodPresentation,
) -> None:
    repeated = make_fact(COARSE_DIMENSION, 12)
    builds: tuple[Callable[[], object], ...] = (
        lambda: SystemRealization(SystemId("s"), MatrixId("m"), (repeated, repeated)),
        lambda: StrategyProvenance(
            GenerationStrategyKind.RESIDUALS,
            rows=10,
            parameters=(repeated, repeated),
            seed=DerivedSeed(),
        ),
        lambda: GroupMethodPresentation(
            prepared=_prepared(amg, ()), invariant_facts=(repeated, repeated)
        ),
    )
    for build in builds:
        with pytest.raises(DuplicateFactKeyError):
            build()


def test_cohort_returns_the_prepared_presentation_of_a_known_method(
    prepared_presentation: PreparedComparisonPresentation,
) -> None:
    assert prepared_presentation.method(PreconditionerName("jacobi")).method_id == "jacobi"
    with pytest.raises(MissingMethodPresentationError):
        prepared_presentation.method(PreconditionerName("absent"))
