"""Method-workload execution records canonical setup and solve lifecycles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import torch
from mlflow.tracking import MlflowClient

from neuralls.composition.comparison import comparison_run
from neuralls.composition.comparison._preconditioner_setup import PreconditionerService
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.composition.comparison.models import (
    MatrixWorkload,
    ResolvedMethod,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models import (
    MeasuredPeakMemory,
    SetupCompleted,
    SetupFailed,
    SolveFailed,
)
from neuralls.domain.solver.models.benchmark_events import (
    ExactSolutionUnavailable,
    MeasuredResidual,
    SolveConverged,
    UnmeasuredResidual,
)
from neuralls.domain.solver.models.cg_result import CGComparisonResult
from neuralls.domain.solver.models.config import SolverParams
from neuralls.domain.solver.models.energy_error import EnergyErrorFailed
from neuralls.domain.solver.models.workload import (
    CompleteWorkloadSummary,
    IncompleteWorkloadSummary,
)
from neuralls.domain.solver.reporting.aggregation import summarize_method_workload
from neuralls.domain.solver.reporting.event_frames import (
    build_convergence_frame,
    build_solve_frame,
    validate_decoded_solve_frame,
)
from neuralls.domain.solver.reporting.observations import Outcome, solve_outcome
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import ComputeDevice, DatasetId
from tests.composition.workload_support import DIAGONAL, matrix_bundle
from tests.fakes.generation_timings import InMemoryGenerationTimingStore
from tests.loaders_support import CPU
from tests.measurement_support import NO_REFERENCE
from tests.presentation_support import PreparedMethodFactory

type CapturedLog = Callable[[str], list[str]]


@pytest.fixture
def one_system_bundle() -> MatrixWorkload:
    return matrix_bundle(1)


@pytest.fixture
def two_matrix_bundles() -> tuple[MatrixWorkload, MatrixWorkload]:
    return matrix_bundle(1, n_rhs=2), matrix_bundle(2, n_rhs=2)


def _solved_result(name: str, *, seconds: float = 2.0) -> CGComparisonResult:
    return CGComparisonResult(
        x=np.ones(2),
        converged=True,
        iterations=3,
        residual=1e-8,
        residual_abs=1e-8,
        residual_history_rel=[1.0, 1e-8],
        residual_history_abs=[1.0, 1e-8],
        preconditioner=name,
        initial_guess=np.zeros(2),
        exact_error=None,
        rhs_norm=1.0,
        breakdown=False,
        solve_time_seconds=seconds,
        solve_peak_memory_bytes=64,
        solve_time_samples=(1.0, 2.0, 3.0),
        solve_device=ComputeDevice.CPU,
    )


def test_setup_failure_is_an_incomplete_zero_attempt_workload(
    monkeypatch: pytest.MonkeyPatch,
    one_system_bundle: MatrixWorkload,
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    captured_log: CapturedLog,
    training_runs: MlflowClient,
) -> None:
    """The executor must retain a failed setup without inventing solve attempts."""
    from neuralls.composition.comparison import comparison_run
    from neuralls.composition.comparison.comparison_run import execute_method_workload

    def fail_setup(*args: object, **kwargs: object) -> object:
        raise RuntimeError("setup broke")

    monkeypatch.setattr(comparison_run, "_build_scheduled", fail_setup)
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))

    messages = captured_log("WARNING")
    workload = execute_method_workload(
        method,
        (one_system_bundle,),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    assert len(workload.setup_events) == 1
    failed_setup = workload.setup_events[0]
    assert isinstance(failed_setup.outcome, SetupFailed)
    assert isinstance(failed_setup.peak_memory, MeasuredPeakMemory)
    assert failed_setup.samples_s
    assert workload.solve_attempts == ()
    assert workload.planned == (one_system_bundle.members[0].tag,)
    assert len(workload.diagnostics) == 1
    failed_diagnostic = workload.diagnostics[0][1]
    assert failed_diagnostic.preconditioner == method.name
    assert failed_diagnostic.converged is False
    assert failed_diagnostic.error is not None
    summary = summarize_method_workload(
        method.name,
        workload.planned,
        workload.setup_events,
        workload.solve_attempts,
        workload.workload_peak_memory,
    )
    assert isinstance(summary, IncompleteWorkloadSummary)
    assert summary.n_attempted_rhs == 0
    assert len(messages) == 1
    assert messages == [
        (
            "Recoverable setup failure for Jacobi on comparison matrix set Test problem | CG Errors "
            "(k=20, N=100), matrix 1: RuntimeError: setup broke"
        )
    ]


@pytest.mark.parametrize(
    "preconditioner_type",
    (PreconditionerType.IDENTITY, PreconditionerType.JACOBI),
)
def test_one_setup_per_matrix_reuses_exact_state_only_for_sibling_rhs(
    monkeypatch: pytest.MonkeyPatch,
    two_matrix_bundles: tuple[MatrixWorkload, MatrixWorkload],
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    preconditioner_type: PreconditionerType,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    training_runs: MlflowClient,
) -> None:
    """Static and matrix-dependent methods both get fresh state per matrix."""
    from neuralls.composition.comparison import comparison_run

    states: list[object] = []

    def solve(
        matrix: torch.Tensor,
        rhs: torch.Tensor,
        preconditioner: object,
        *,
        name: str,
        **kwargs: object,
    ) -> CGComparisonResult:
        del matrix, rhs, kwargs
        states.append(preconditioner)
        return _solved_result(name)

    monkeypatch.setattr(comparison_run, "solve_system", solve)
    monkeypatch.setattr(comparison_run, "compute_reference_solution", lambda *a, **k: NO_REFERENCE)
    method = ResolvedMethod(StandardPreconditionerConfig(type=preconditioner_type))

    workload = comparison_run.execute_method_workload(
        method,
        two_matrix_bundles,
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    assert len(workload.setup_events) == 2
    assert all(isinstance(event.outcome, SetupCompleted) for event in workload.setup_events)
    assert len(workload.solve_attempts) == 4
    assert {event.setup_device for event in workload.setup_events} == {ComputeDevice.CPU}
    assert {attempt.solve_device for attempt in workload.solve_attempts} == {ComputeDevice.CPU}
    assert states[0] is states[1]
    assert states[2] is states[3]
    assert states[0] is not states[2]


def test_classical_operands_stay_cpu_resident_whatever_the_model_device(
    monkeypatch: pytest.MonkeyPatch,
    one_system_bundle: MatrixWorkload,
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    training_runs: MlflowClient,
) -> None:
    """The session device is the neural-model device; a classical method's matrix, RHS and
    preconditioner stay on the CPU so torchalg's placement, not that device, picks the solve's.

    ``meta`` stands in for a GPU model device on this CPU-only test host: staging an operand
    there would show up as a non-CPU tensor here.
    """
    from neuralls.composition.comparison import comparison_run

    devices: list[tuple[torch.device, torch.device]] = []

    def solve(
        matrix: torch.Tensor, rhs: torch.Tensor, preconditioner: object, *, name: str, **_: object
    ) -> CGComparisonResult:
        del preconditioner
        devices.append((matrix.device, rhs.device))
        return _solved_result(name)

    monkeypatch.setattr(comparison_run, "solve_system", solve)
    monkeypatch.setattr(comparison_run, "compute_reference_solution", lambda *a, **k: NO_REFERENCE)
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.JACOBI))

    workload = comparison_run.execute_method_workload(
        method,
        (one_system_bundle,),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=torch.device("meta"),
        fit_device=torch.device("meta"),
        timings=InMemoryGenerationTimingStore(),
    )

    assert all(isinstance(event.outcome, SetupCompleted) for event in workload.setup_events)
    assert devices == [(CPU, CPU)]


def test_reference_is_factored_once_per_matrix_from_the_stored_matrix(
    monkeypatch: pytest.MonkeyPatch,
    two_matrix_bundles: tuple[MatrixWorkload, MatrixWorkload],
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    training_runs: MlflowClient,
) -> None:
    """Each matrix is factored once for all its RHS, from the stored matrix object itself,
    never from the representation a method solves with (neural methods densify theirs)."""
    from neuralls.composition.comparison import comparison_run

    factored: list[torch.Tensor] = []

    def record(matrix: torch.Tensor) -> ExactSolutionUnavailable:
        factored.append(matrix)
        return NO_REFERENCE

    monkeypatch.setattr(comparison_run, "prepare_reference", record)
    monkeypatch.setattr(
        comparison_run,
        "solve_system",
        lambda *a, name, **k: _solved_result(name),
    )
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))

    comparison_run.execute_method_workload(
        method,
        two_matrix_bundles,
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    assert len(factored) == len(two_matrix_bundles)
    assert all(
        seen is bundle.matrix for seen, bundle in zip(factored, two_matrix_bundles, strict=True)
    )


def test_repeat_samples_are_retained_but_totals_use_one_representative(
    monkeypatch: pytest.MonkeyPatch,
    two_matrix_bundles: tuple[MatrixWorkload, MatrixWorkload],
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    training_runs: MlflowClient,
) -> None:
    from neuralls.composition.comparison import comparison_run

    monkeypatch.setattr(
        comparison_run,
        "solve_system",
        lambda *a, name, **k: _solved_result(name),
    )
    monkeypatch.setattr(comparison_run, "compute_reference_solution", lambda *a, **k: NO_REFERENCE)
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))
    workload = comparison_run.execute_method_workload(
        method,
        two_matrix_bundles,
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    assert all(attempt.samples_s == (1.0, 2.0, 3.0) for attempt in workload.solve_attempts)
    summary = summarize_method_workload(
        method.name,
        workload.planned,
        workload.setup_events,
        workload.solve_attempts,
        workload.workload_peak_memory,
    )
    assert isinstance(summary, CompleteWorkloadSummary)
    assert summary.workload_solve_s == 8.0
    assert summary.workload_solve_s != sum(
        sample for attempt in workload.solve_attempts for sample in attempt.samples_s
    )


def test_io_reference_and_reporting_stay_outside_online_timers(
    monkeypatch: pytest.MonkeyPatch,
    one_system_bundle: MatrixWorkload,
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    training_runs: MlflowClient,
) -> None:
    """Only preparation/binding and the solver occupy online timer regions."""
    from neuralls.composition.comparison import comparison_run
    from neuralls.shared.device import TimedRuns

    trace: list[str] = []

    monkeypatch.setattr(
        comparison_run,
        "_load_extra_inputs",
        lambda *a, **k: trace.append("data-read") or (),
    )
    monkeypatch.setattr(
        comparison_run.PreconditionerService,
        "preload",
        lambda *a, **k: trace.append("checkpoint-read"),
    )

    def timed_setup(
        run: Callable[[], object], *args: object, **kwargs: object
    ) -> TimedRuns[object]:
        del args, kwargs
        trace.append("setup-timer:start")
        value = run()
        trace.append("setup-timer:end")
        return TimedRuns(value, 1.0, (0.5, 1.5), 10)

    monkeypatch.setattr(comparison_run, "repeat_timed_outcome", timed_setup)
    build = comparison_run._build_scheduled_and_bind

    def build_and_bind(*args: object, **kwargs: object) -> object:
        trace.append("convert-bind")
        return build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(comparison_run, "_build_scheduled_and_bind", build_and_bind)
    monkeypatch.setattr(
        comparison_run,
        "compute_reference_solution",
        lambda *a, **k: trace.append("reference") or NO_REFERENCE,
    )

    def solve(*args: object, name: str, **kwargs: object) -> object:
        del args, kwargs
        trace.extend(("solve-timer:start", "solver", "solve-timer:end"))
        return _solved_result(name)

    monkeypatch.setattr(comparison_run, "solve_system", solve)
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))

    comparison_run.execute_method_workload(
        method,
        (one_system_bundle,),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    assert trace == [
        "data-read",
        "checkpoint-read",
        "setup-timer:start",
        "convert-bind",
        "setup-timer:end",
        "setup-timer:start",
        "convert-bind",
        "setup-timer:end",
        "reference",
        "solve-timer:start",
        "solver",
        "solve-timer:end",
    ]


def test_solver_failure_retains_measured_attempt(
    monkeypatch: pytest.MonkeyPatch,
    one_system_bundle: MatrixWorkload,
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    captured_log: CapturedLog,
    training_runs: MlflowClient,
) -> None:
    from neuralls.composition.comparison import comparison_run
    from neuralls.domain.solver import comparison as solver_comparison

    monkeypatch.setattr(comparison_run, "compute_reference_solution", lambda *a, **k: NO_REFERENCE)

    def fail_solve(*args: object, **kwargs: object) -> object:
        raise RuntimeError("solver broke")

    monkeypatch.setattr(solver_comparison, "_solve_one", fail_solve)
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))

    messages = captured_log("WARNING")
    workload = comparison_run.execute_method_workload(
        method,
        (one_system_bundle,),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    assert len(workload.solve_attempts) == 1
    attempt = workload.solve_attempts[0]
    assert isinstance(attempt.outcome, SolveFailed)
    assert isinstance(attempt.peak_memory, MeasuredPeakMemory)
    assert attempt.samples_s
    # The stubbed reference is unavailable (one warning), then the solve fails (one warning).
    assert len(messages) == 2


def _solve_converged(*_args: object, name: str, **_kwargs: object) -> CGComparisonResult:
    return _solved_result(name)


def _solve_without_energy_metric(
    *_args: object, name: str, **_kwargs: object
) -> CGComparisonResult:
    return replace(_solved_result(name), energy_error=EnergyErrorFailed("bad trace"))


def _no_reference(*_args: object, **_kwargs: object) -> object:
    return NO_REFERENCE


@pytest.mark.parametrize(
    ("patches", "params_change", "expected_warnings"),
    [
        ({"prepare_reference": _no_reference, "solve_system": _solve_converged}, {}, 2),
        ({"compute_reference_solution": _no_reference, "solve_system": _solve_converged}, {}, 4),
        (
            {"solve_system": _solve_converged},
            {"rtol": 1e-14, "reference_precision_margin": 1e-4},
            1,
        ),
        ({"solve_system": _solve_without_energy_metric}, {}, 4),
    ],
    ids=[
        "failed-factorization-once-per-matrix",
        "failed-reference-solve-per-rhs",
        "clamped-reference-target-once-per-method",
        "failed-energy-metric-per-rhs",
    ],
)
def test_a_degraded_exact_metric_is_reported_once_per_its_scope(
    monkeypatch: pytest.MonkeyPatch,
    patches: dict[str, Callable[..., object]],
    params_change: dict[str, float],
    expected_warnings: int,
    two_matrix_bundles: tuple[MatrixWorkload, MatrixWorkload],
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    captured_log: CapturedLog,
    training_runs: MlflowClient,
) -> None:
    """Every solve still runs; the warning is per matrix, per RHS or per method, as the cause.

    Two matrices with two RHS each: a failed factorization warns per matrix, a failed reference
    solve or energy metric per RHS, and an rtol * margin below the float64 floor (clamped) once
    for the whole method.
    """
    from neuralls.composition.comparison import comparison_run

    for name, replacement in patches.items():
        monkeypatch.setattr(comparison_run, name, replacement)
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))

    messages = captured_log("WARNING")
    workload = comparison_run.execute_method_workload(
        method,
        two_matrix_bundles,
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=replace(solver_params, **params_change),
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        timings=InMemoryGenerationTimingStore(),
        device=CPU,
        fit_device=CPU,
    )

    assert len(workload.solve_attempts) == 4
    assert len(messages) == expected_warnings


@pytest.fixture
def poison_rhs_ordinal_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the solver return a NaN iterate for the right-hand side of ordinal 1 only."""
    from neuralls.domain.solver import comparison as solver_comparison

    real_solve = solver_comparison._solve_one

    def solve(
        A: torch.Tensor, b: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, object]:
        x, info = real_solve(A, b, *args, **kwargs)  # type: ignore[arg-type]
        return (torch.full_like(x, float("nan")), info) if b[1] == 2.0 else (x, info)

    monkeypatch.setattr(solver_comparison, "_solve_one", solve)


@pytest.mark.usefixtures("poison_rhs_ordinal_one")
def test_a_non_finite_iterate_is_stored_as_a_solver_error_beside_a_good_solve(
    two_matrix_bundles: tuple[MatrixWorkload, MatrixWorkload],
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    captured_log: CapturedLog,
    training_runs: MlflowClient,
) -> None:
    """One diverged solve must not abort the matrix: it is stored as a failed attempt."""
    from neuralls.composition.comparison import comparison_run

    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.JACOBI))

    messages = captured_log("WARNING")
    workload = comparison_run.execute_method_workload(
        method,
        (two_matrix_bundles[0],),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    good, poisoned = workload.solve_attempts
    assert isinstance(good.outcome, SolveConverged)
    assert isinstance(good.residual, MeasuredResidual)
    # Jacobi solves the diagonal system in one iteration, which the stored reason keeps.
    assert poisoned.outcome == SolveFailed(0, "non-finite iterate after 1 iterations")
    assert poisoned.residual == UnmeasuredResidual()
    assert len(workload.diagnostics) == 2
    assert len(messages) == 1
    rows = build_solve_frame(workload.solve_attempts).to_dicts()
    assert [solve_outcome(row["solve_status"], row["residual_status"]) for row in rows] == [
        Outcome.CONVERGED,
        Outcome.SOLVER_ERROR,
    ]
    validate_decoded_solve_frame(build_solve_frame(workload.solve_attempts))
    convergence = build_convergence_frame(workload.method, workload.diagnostics)
    assert set(convergence["system_id"]) == {str(good.system_id)}


FAILING_MATRIX_ID = 1
HEALTHY_MATRIX_ID = 2
BUILD_ERROR = KeyError("checkpoint key missing")


@pytest.fixture
def fail_build_on_first_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the service raise a non-Runtime/Value error while building for the first matrix."""
    real = PreconditionerService.create_preconditioner

    def create(self: PreconditionerService, matrix, config):
        if float(matrix[0, 0]) == DIAGONAL[0] * FAILING_MATRIX_ID:
            raise BUILD_ERROR
        return real(self, matrix, config)

    monkeypatch.setattr(PreconditionerService, "create_preconditioner", create)


def test_unexpected_build_error_is_a_setup_failure_and_later_matrices_still_run(
    fail_build_on_first_matrix: None,
    solver_params: SolverParams,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
    training_runs: MlflowClient,
) -> None:
    method = ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY))
    failing_bundle = matrix_bundle(FAILING_MATRIX_ID)
    healthy_bundle = matrix_bundle(HEALTHY_MATRIX_ID)

    workload = comparison_run.execute_method_workload(
        method,
        (failing_bundle, healthy_bundle),
        datasets=group_datasets,
        notation=NotationPolicy.default(),
        params=solver_params,
        settings=neuralls_settings,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
        timings=InMemoryGenerationTimingStore(),
    )

    failed, completed = workload.setup_events
    assert isinstance(failed.outcome, SetupFailed)
    assert isinstance(completed.outcome, SetupCompleted)
    assert [attempt.matrix_id for attempt in workload.solve_attempts] == [healthy_bundle.matrix_id]
    breakdowns = {system_id: result.breakdown for system_id, result in workload.diagnostics}
    assert breakdowns == {
        failing_bundle.members[0].tag.system_id: True,
        healthy_bundle.members[0].tag.system_id: False,
    }
