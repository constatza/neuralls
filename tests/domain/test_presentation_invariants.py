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


@pytest.mark.parametrize(
    ("compact", "error", "match"),
    [
        pytest.param((THETA, LEVELS), ValueError, "configured order", id="reordered"),
        pytest.param((ALPHA,), ValueError, "not a configured fact", id="not-configured"),
        pytest.param(
            (make_fact(MULTIGRID_LEVELS, 4),),
            ValueError,
            "not a configured fact",
            id="configured-key-other-value",
        ),
        pytest.param((LEVELS, LEVELS), DuplicateFactKeyError, None, id="repeated-key"),
    ],
)
def test_compact_facts_outside_the_configured_sequence_are_rejected(
    amg: StandaloneMethodPresentation,
    compact: tuple[ScientificFact, ...],
    error: type[Exception],
    match: str | None,
) -> None:
    with pytest.raises(error, match=match):
        _prepared(amg, compact)


_REPEATED = make_fact(COARSE_DIMENSION, 12)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda amg: SystemRealization(SystemId("s"), MatrixId("m"), (_REPEATED, _REPEATED)),
            id="system-realization",
        ),
        pytest.param(
            lambda amg: StrategyProvenance(
                GenerationStrategyKind.RESIDUALS,
                rows=10,
                parameters=(_REPEATED, _REPEATED),
                seed=DerivedSeed(),
            ),
            id="strategy-provenance",
        ),
        pytest.param(
            lambda amg: GroupMethodPresentation(
                prepared=_prepared(amg, ()), invariant_facts=(_REPEATED, _REPEATED)
            ),
            id="group-presentation",
        ),
    ],
)
def test_presentation_carriers_reject_a_repeated_fact_key(
    amg: StandaloneMethodPresentation,
    build: Callable[[StandaloneMethodPresentation], object],
) -> None:
    with pytest.raises(DuplicateFactKeyError):
        build(amg)


def test_cohort_returns_the_prepared_presentation_of_a_known_method(
    prepared_presentation: PreparedComparisonPresentation,
) -> None:
    assert prepared_presentation.method(PreconditionerName("jacobi")).method_id == "jacobi"
    with pytest.raises(MissingMethodPresentationError):
        prepared_presentation.method(PreconditionerName("absent"))
