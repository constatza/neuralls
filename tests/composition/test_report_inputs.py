"""The observation view and reference states of a report, rebuilt from its methods' results."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from neuralls.composition.comparison.postprocessing.report_inputs import (
    ReferenceNotAMethodError,
    observation_view,
    system_references,
)
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceFailed,
    ReferenceNotRun,
    ReferenceSelection,
    ReferenceSetting,
    ReferenceUnavailable,
)
from neuralls.domain.presentation.methods import ExecutedMethod, PreparedComparisonPresentation
from neuralls.domain.solver.models.cost import NotApplicable
from neuralls.domain.solver.reporting.observations import observations_of_methods
from neuralls.platform.config.models.preconditioner import parse_preconditioner_config
from neuralls.platform.reporting.stored_benchmark import StoredBenchmark, StoredMethod
from neuralls.shared.types import PreconditionerName
from tests.environment_support import SESSION_MACHINE
from tests.figure_support import JACOBI_RESULT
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
            name=method,
            config_digest="sha256:" + "d" * 64,
            config=parse_preconditioner_config({"name": str(method), "type": "identity"}),
            presentation=ExecutedMethod(cohort.method(method), ()),
            fit=NotApplicable(),
            systems=provenance_for(PLANNED),
            setup_events=events.frames().setup_events,
            solve_attempts=events.frames().solve_attempts,
            convergence=events.frames().convergence,
            source=JACOBI_RESULT,
            generation=NotApplicable(),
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
JACOBI_TYPO = PreconditionerName("jacobbi")
JACOBI_FAILED = ReferenceFailed("RuntimeError", "setup diverged")


_REFERENCE_CASES: tuple[
    tuple[
        ReferenceSetting,
        tuple[PreconditionerName, ...],
        dict[PreconditionerName, ReferenceFailed],
        ReferenceSelection,
    ],
    ...,
] = (
    (NoReferenceConfigured(), (AMG, JACOBI), {}, NoReferenceConfigured()),
    (ConfiguredReference(JACOBI), (AMG, JACOBI), {}, ConfiguredReference(JACOBI)),
    (
        ConfiguredReference(JACOBI),
        (AMG,),
        {JACOBI: JACOBI_FAILED},
        ReferenceUnavailable(JACOBI, JACOBI_FAILED),
    ),
    (ConfiguredReference(JACOBI), (AMG,), {}, ReferenceUnavailable(JACOBI, ReferenceNotRun())),
)


def test_the_report_resolves_the_reference_on_each_system_from_the_method_results(
    stored_methods: tuple[StoredMethod, ...],
) -> None:
    """A failed or missing result plans no system, so as a reference it is unavailable."""

    def references(
        setting: ReferenceSetting,
        stored: tuple[PreconditionerName, ...],
        failed: dict[PreconditionerName, ReferenceFailed],
    ) -> dict[object, ReferenceSelection]:
        benchmark = StoredBenchmark(
            methods=tuple(method for method in stored_methods if method.name in stored),
            datasets={},
            machine=SESSION_MACHINE,
        )
        return dict(system_references(benchmark, (AMG, JACOBI), failed, setting))

    assert [
        references(setting, stored, failed) for setting, stored, failed, _ in _REFERENCE_CASES
    ] == [{tag.system_id: expected for tag in PLANNED} for _, _, _, expected in _REFERENCE_CASES]


def test_a_reference_that_is_no_method_of_the_report_is_a_configuration_error(
    stored_methods: tuple[StoredMethod, ...],
) -> None:
    benchmark = StoredBenchmark(methods=stored_methods, datasets={}, machine=SESSION_MACHINE)

    with pytest.raises(ReferenceNotAMethodError) as raised:
        system_references(
            benchmark, (AMG, IC0, JACOBI), {IC0: JACOBI_FAILED}, ConfiguredReference(JACOBI_TYPO)
        )

    assert (raised.value.reference, raised.value.methods) == (JACOBI_TYPO, [AMG, IC0, JACOBI])
