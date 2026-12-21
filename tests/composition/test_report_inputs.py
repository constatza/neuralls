"""The observation view and reference states of a stored session, rebuilt from its method artifacts."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from neuralls.composition.comparison.postprocessing.report_inputs import (
    observation_view,
    system_references,
)
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceSelection,
    ReferenceUnavailable,
)
from neuralls.domain.presentation.methods import ExecutedMethod, PreparedComparisonPresentation
from neuralls.domain.solver.models.cost import NO_OFFLINE_COST
from neuralls.domain.solver.reporting.observations import observations_of_methods
from neuralls.platform.config.models.preconditioner import parse_preconditioner_config
from neuralls.platform.reporting.stored_benchmark import StoredBenchmark, StoredMethod
from neuralls.shared.types import PreconditionerName
from tests.observation_support import (
    AMG,
    JACOBI,
    PLANNED,
    MethodEvents,
    amg_events,
    jacobi_events,
)
from tests.provenance_support import provenance_for


@pytest.fixture
def stored_events() -> dict[PreconditionerName, MethodEvents]:
    """The events ``amg`` and ``jacobi`` stored."""
    return {AMG: amg_events(), JACOBI: jacobi_events()}


@pytest.fixture
def stored_methods(
    prepared_cohort: Callable[..., PreparedComparisonPresentation],
    stored_events: dict[PreconditionerName, MethodEvents],
) -> tuple[StoredMethod, ...]:
    """``amg`` and ``jacobi`` as stored: validated provenance plus the event and convergence tables."""
    cohort = prepared_cohort(str(AMG), str(JACOBI))
    return tuple(
        StoredMethod(
            run_id=f"run-{method}",
            name=method,
            config_digest="sha256:" + "d" * 64,
            config=parse_preconditioner_config({"name": str(method), "type": "identity"}),
            presentation=ExecutedMethod(cohort.method(method), ()),
            offline=NO_OFFLINE_COST,
            systems=provenance_for(PLANNED),
            setup_events=events.frames().setup_events,
            solve_attempts=events.frames().solve_attempts,
            convergence=events.frames().convergence,
        )
        for method, events in stored_events.items()
    )


def test_the_view_of_a_stored_session_is_the_view_of_its_event_frames(
    stored_methods: tuple[StoredMethod, ...],
    stored_events: dict[PreconditionerName, MethodEvents],
) -> None:
    view = observation_view(stored_methods)

    expected = observations_of_methods(
        {method: events.frames() for method, events in stored_events.items()}
    )
    assert view.equals(expected)
    assert view.height == 18


IC0 = PreconditionerName("ic0")


@pytest.mark.parametrize(
    ("reference", "stored", "expected"),
    [
        (None, (AMG, JACOBI), NoReferenceConfigured()),
        (JACOBI, (AMG, JACOBI), ConfiguredReference(JACOBI)),
        (
            JACOBI,
            (AMG,),
            ReferenceUnavailable(
                JACOBI, "no finished result for this system; methods with one: amg"
            ),
        ),
        (
            IC0,
            (AMG, JACOBI),
            ReferenceUnavailable(
                IC0, "no finished result for this system; methods with one: amg, jacobi"
            ),
        ),
    ],
    ids=["none-configured", "compared", "method-failed", "never-compared"],
)
def test_the_report_resolves_the_reference_on_each_system_from_the_stored_methods(
    stored_methods: tuple[StoredMethod, ...],
    reference: PreconditionerName | None,
    stored: tuple[PreconditionerName, ...],
    expected: ReferenceSelection,
) -> None:
    """A failed method run is not in the session, so as a reference it is unavailable."""
    session = StoredBenchmark(
        methods=tuple(method for method in stored_methods if method.name in stored), datasets={}
    )

    references = system_references(session, reference)

    assert references == {tag.system_id: expected for tag in PLANNED}
