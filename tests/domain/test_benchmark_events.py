"""Tests for typed raw setup and solve benchmark events."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from neuralls.domain.solver.models.benchmark_events import (
    MatrixSetupEvent,
    MeasuredPeakMemory,
    SetupCompleted,
    SolveAttempt,
    SolveConverged,
    SolveFailed,
    SystemTag,
)
from neuralls.shared.device import SingleRun
from neuralls.shared.types import (
    ComputeDevice,
    DatasetId,
    MatrixId,
    PreconditionerName,
    SetupEventId,
    SystemId,
)
from tests.measurement_support import NO_REFERENCE, NO_RESIDUAL
from tests.recipe_support import GAUSSIAN, SINE


@pytest.fixture
def dataset_id() -> DatasetId:
    """A stable comparison dataset identity."""
    return DatasetId("ds")


@pytest.fixture
def matrix_id() -> MatrixId:
    """A physical matrix identity within the comparison dataset."""
    return MatrixId(7)


@pytest.fixture
def system_id() -> SystemId:
    """A stable solved-system identity."""
    return SystemId("ds-7-0")


@pytest.fixture
def method() -> PreconditionerName:
    """A preconditioner identity."""
    return PreconditionerName("amg")


@pytest.fixture
def setup_event_id() -> SetupEventId:
    """A stable setup-event identity."""
    return SetupEventId("amg:ds:7")


@pytest.fixture
def measured_memory() -> MeasuredPeakMemory:
    """A known peak-memory measurement."""
    return MeasuredPeakMemory(bytes=4096)


@pytest.fixture
def setup_event(
    dataset_id: DatasetId,
    matrix_id: MatrixId,
    method: PreconditionerName,
    measured_memory: MeasuredPeakMemory,
    setup_event_id: SetupEventId,
) -> MatrixSetupEvent:
    """A completed matrix setup event retaining every raw observation."""
    return MatrixSetupEvent(
        event_id=setup_event_id,
        dataset=dataset_id,
        matrix_id=matrix_id,
        method=method,
        setup_s=1.25,
        samples_s=(1.0, 1.25, 1.5),
        peak_memory=measured_memory,
        outcome=SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
        setup_device=ComputeDevice.CPU,
        n_dofs=4,
    )


@pytest.fixture
def solve_attempt(
    dataset_id: DatasetId,
    matrix_id: MatrixId,
    method: PreconditionerName,
    measured_memory: MeasuredPeakMemory,
    setup_event_id: SetupEventId,
    system_id: SystemId,
) -> SolveAttempt:
    """A converged solve attempt retaining every raw observation."""
    return SolveAttempt(
        setup_event_id=setup_event_id,
        system_id=system_id,
        dataset=dataset_id,
        recipe=SINE,
        matrix_id=matrix_id,
        rhs_ordinal=0,
        method=method,
        solve_s=0.75,
        samples_s=(0.5, 0.75, 1.0),
        peak_memory=measured_memory,
        outcome=SolveConverged(iterations=4, final_relative_residual=1e-9),
        residual=NO_RESIDUAL,
        exact_reference=NO_REFERENCE,
        repeats=SingleRun(),
        solve_device=ComputeDevice.CPU,
    )


def test_canonical_floats_must_be_finite(
    setup_event: MatrixSetupEvent, solve_attempt: SolveAttempt
) -> None:
    """Non-finite measurements cannot be canonical benchmark facts."""
    for invalid_value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            replace(setup_event, setup_s=invalid_value)
        with pytest.raises(ValueError):
            replace(setup_event, samples_s=(invalid_value,))
        with pytest.raises(ValueError):
            replace(solve_attempt, solve_s=invalid_value)
        with pytest.raises(ValueError):
            replace(solve_attempt, samples_s=(invalid_value,))
        with pytest.raises(ValueError):
            replace(
                solve_attempt,
                outcome=SolveConverged(iterations=4, final_relative_residual=invalid_value),
            )


NEGATIVE_QUANTITIES: tuple[Callable[[], object], ...] = (
    lambda: MeasuredPeakMemory(bytes=-1),
    lambda: SolveConverged(iterations=-1, final_relative_residual=0.0),
    lambda: SolveConverged(iterations=1, final_relative_residual=-1.0),
    lambda: SolveFailed(iterations=-1, reason="iteration limit"),
    lambda: SystemTag(
        dataset=DatasetId("ds"),
        recipe=GAUSSIAN,
        matrix_id=MatrixId(7),
        rhs_ordinal=-1,
        system_id=SystemId("ds-7-0"),
    ),
)


def test_a_setup_event_needs_a_matrix_with_at_least_one_row(setup_event: MatrixSetupEvent) -> None:
    with pytest.raises(ValueError):
        replace(setup_event, n_dofs=0)


def test_event_components_reject_negative_quantities() -> None:
    """Negative measurements and ordinals are invalid raw benchmark facts."""
    for factory in NEGATIVE_QUANTITIES:
        with pytest.raises(ValueError):
            factory()
