"""Tests for typed raw setup and solve benchmark events."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from neuralls.domain.solver.models.benchmark_events import (
    MatrixSetupEvent,
    MeasuredPeakMemory,
    SetupCompleted,
    SetupFailed,
    SolveAttempt,
    SolveConverged,
    SolveFailed,
    SystemTag,
    UnknownPeakMemory,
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


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_floats_must_be_finite(
    invalid_value: float, setup_event: MatrixSetupEvent, solve_attempt: SolveAttempt
) -> None:
    """Non-finite measurements cannot be canonical benchmark facts."""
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


def test_setup_event_retains_the_complete_raw_payload(setup_event: MatrixSetupEvent) -> None:
    """Dropping a setup identity, timing, or measurement makes raw aggregation impossible."""
    assert setup_event.event_id == SetupEventId("amg:ds:7")
    assert setup_event.dataset == DatasetId("ds")
    assert setup_event.matrix_id == MatrixId(7)
    assert setup_event.method == PreconditionerName("amg")
    assert setup_event.setup_s == 1.25
    assert setup_event.samples_s == (1.0, 1.25, 1.5)
    assert setup_event.peak_memory == MeasuredPeakMemory(bytes=4096)
    assert setup_event.outcome == SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,))


def test_solve_attempt_retains_the_complete_raw_payload(solve_attempt: SolveAttempt) -> None:
    """Dropping a solve link, timing, or outcome makes workload reporting ambiguous."""
    assert solve_attempt.setup_event_id == SetupEventId("amg:ds:7")
    assert solve_attempt.system_id == SystemId("ds-7-0")
    assert solve_attempt.dataset == DatasetId("ds")
    assert solve_attempt.recipe == SINE
    assert solve_attempt.matrix_id == MatrixId(7)
    assert solve_attempt.rhs_ordinal == 0
    assert solve_attempt.method == PreconditionerName("amg")
    assert solve_attempt.solve_s == 0.75
    assert solve_attempt.samples_s == (0.5, 0.75, 1.0)
    assert solve_attempt.peak_memory == MeasuredPeakMemory(bytes=4096)
    assert solve_attempt.outcome == SolveConverged(iterations=4, final_relative_residual=1e-9)


@pytest.mark.parametrize(
    ("constructor", "arguments"),
    [
        (
            MatrixSetupEvent,
            {
                "dataset": DatasetId("ds"),
                "matrix_id": MatrixId(7),
                "method": PreconditionerName("amg"),
                "setup_s": 1.0,
                "samples_s": (1.0,),
                "peak_memory": UnknownPeakMemory(),
                "outcome": SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
            },
        ),
        (
            MatrixSetupEvent,
            {
                "event_id": SetupEventId("amg:ds:7"),
                "dataset": DatasetId("ds"),
                "matrix_id": MatrixId(7),
                "method": PreconditionerName("amg"),
                "samples_s": (1.0,),
                "peak_memory": UnknownPeakMemory(),
                "outcome": SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
            },
        ),
        (
            MatrixSetupEvent,
            {
                "event_id": SetupEventId("amg:ds:7"),
                "dataset": DatasetId("ds"),
                "matrix_id": MatrixId(7),
                "method": PreconditionerName("amg"),
                "setup_s": 1.0,
                "peak_memory": UnknownPeakMemory(),
                "outcome": SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
            },
        ),
        (
            MatrixSetupEvent,
            {
                "event_id": SetupEventId("amg:ds:7"),
                "dataset": DatasetId("ds"),
                "matrix_id": MatrixId(7),
                "method": PreconditionerName("amg"),
                "setup_s": 1.0,
                "samples_s": (1.0,),
                "outcome": SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
            },
        ),
        (
            SolveAttempt,
            {
                "system_id": SystemId("ds-7-0"),
                "dataset": DatasetId("ds"),
                "recipe": GAUSSIAN,
                "matrix_id": MatrixId(7),
                "rhs_ordinal": 0,
                "method": PreconditionerName("amg"),
                "solve_s": 1.0,
                "samples_s": (1.0,),
                "peak_memory": UnknownPeakMemory(),
                "outcome": SolveConverged(iterations=1, final_relative_residual=0.0),
            },
        ),
        (
            SolveAttempt,
            {
                "setup_event_id": SetupEventId("amg:ds:7"),
                "system_id": SystemId("ds-7-0"),
                "dataset": DatasetId("ds"),
                "recipe": GAUSSIAN,
                "matrix_id": MatrixId(7),
                "rhs_ordinal": 0,
                "method": PreconditionerName("amg"),
                "samples_s": (1.0,),
                "peak_memory": UnknownPeakMemory(),
                "outcome": SolveConverged(iterations=1, final_relative_residual=0.0),
            },
        ),
        (
            SolveAttempt,
            {
                "setup_event_id": SetupEventId("amg:ds:7"),
                "system_id": SystemId("ds-7-0"),
                "dataset": DatasetId("ds"),
                "recipe": GAUSSIAN,
                "matrix_id": MatrixId(7),
                "rhs_ordinal": 0,
                "method": PreconditionerName("amg"),
                "solve_s": 1.0,
                "peak_memory": UnknownPeakMemory(),
                "outcome": SolveConverged(iterations=1, final_relative_residual=0.0),
            },
        ),
        (
            SolveAttempt,
            {
                "setup_event_id": SetupEventId("amg:ds:7"),
                "system_id": SystemId("ds-7-0"),
                "dataset": DatasetId("ds"),
                "recipe": GAUSSIAN,
                "matrix_id": MatrixId(7),
                "rhs_ordinal": 0,
                "method": PreconditionerName("amg"),
                "solve_s": 1.0,
                "samples_s": (1.0,),
                "outcome": SolveConverged(iterations=1, final_relative_residual=0.0),
            },
        ),
    ],
)
def test_events_require_identity_timing_samples_and_memory(
    constructor: type[MatrixSetupEvent | SolveAttempt], arguments: dict[str, object]
) -> None:
    """Defaults for raw identities or measurements would fabricate benchmark data."""
    with pytest.raises(TypeError):
        constructor(**arguments)


def test_solve_outcomes_are_disjoint() -> None:
    """A failed solve has a reason, while a converged solve has a final residual."""
    with pytest.raises(TypeError):
        SolveConverged(iterations=4, final_relative_residual=1e-9, reason="iteration limit")
    with pytest.raises(TypeError):
        SolveFailed(iterations=100, reason="iteration limit", final_relative_residual=1e-9)


def test_setup_outcomes_are_disjoint() -> None:
    """A completed setup has no failure reason and a failed setup must retain one."""
    with pytest.raises(TypeError):
        with_reason: dict[str, object] = {"reason": "factorization failed"}
        SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,), **with_reason)
    with pytest.raises(TypeError):
        missing_reason: dict[str, object] = {}
        SetupFailed(**missing_reason)


@pytest.mark.parametrize(
    "factory",
    [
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
    ],
)
def test_event_components_reject_negative_quantities(factory: Callable[[], object]) -> None:
    """Negative measurements and ordinals are invalid raw benchmark facts."""
    with pytest.raises(ValueError):
        factory()
