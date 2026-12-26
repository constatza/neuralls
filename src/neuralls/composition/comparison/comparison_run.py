"""One comparison run across all configured preconditioners — pure orchestration entry point."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import assert_never

import numpy as np
import torch
from loguru import logger
from torchalg.preconditioners.base import Preconditioner
from torchalg.utils.weak_cache import fresh_memos

from neuralls.composition.comparison._method_fit import (
    FittedLocalSA,
    FittedPOD,
    MethodFit,
    MethodFitFailed,
    NoMethodFit,
    fit_cost,
    fitted_coarse_space,
)
from neuralls.composition.comparison._preconditioner_setup import (
    PreconditionerService,
    _bind_extra_inputs,
    _load_extra_inputs,
    _schedule_preconditioner,
    capture_system_realizations,
    setup_config_for_matrix,
    setup_fingerprint,
)
from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    origin_evidence,
)
from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    MatrixWorkload,
    ResolvedMethod,
)
from neuralls.composition.comparison.trained_methods import RunnableMethod
from neuralls.composition.preconditioners.checkpoint_store import CheckpointLoaders, CheckpointStore
from neuralls.composition.preconditioners.default_services import FS_FIT_DATA
from neuralls.domain.presentation.methods import (
    ExecutedMethod,
    PreparedMethodPresentation,
    SystemRealization,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.comparison import (
    PreparedReference,
    Reference,
    _to_numpy,
    compute_reference_solution,
    prepare_reference,
    solve_system,
)
from neuralls.domain.solver.error_metrics import ReferenceSolver, reference_target
from neuralls.domain.solver.models.benchmark_events import (
    ExactSolutionUnavailable,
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
from neuralls.domain.solver.models.cg_result import CGComparisonResult
from neuralls.domain.solver.models.config import SolverParams
from neuralls.domain.solver.models.cost import FitStage
from neuralls.domain.solver.models.energy_error import EnergyErrorFailed, EnergyErrorUnavailable
from neuralls.domain.solver.models.plot_style import PreconditionerPlotStyle
from neuralls.platform.config.models.preconditioner import PreconditionerConfig, PreconditionerType
from neuralls.platform.config.models.preconditioner_family import (
    pod_color_key,
    preconditioner_family,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.benchmark_events import method_config_digest
from neuralls.platform.tracking.run_names import render_dataset_label, render_method_label
from neuralls.shared.device import (
    FailedTimedRuns,
    TimedRuns,
    Unchecked,
    WorkloadMemoryObserver,
    is_out_of_memory,
    release_device_memory,
    repeat_timed_outcome,
)
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.timing import TimingRepeatPolicy
from neuralls.shared.types import (
    ComputeDevice,
    DatasetId,
    PreconditionerName,
    SetupEventId,
    SystemId,
)

_CPU = torch.device("cpu")
_LOG_NOTATION = NotationPolicy.default()
"""What log lines call methods and datasets: the case's own notation is the report's."""
MIN_WARM_MEMO_WARMUP = 1
"""Warm-memo timing needs one warm-up execution to fill the memos it then keeps."""


def _breakdown_result(name: str, *, rhs: torch.Tensor, error: str) -> CGComparisonResult:
    """Stand-in result for a preconditioner that failed to build (e.g. IC(0) breakdown).

    Mirrors the shape ``solve_system`` already produces for a solver
    failure (``domain/solver/comparison.py``), so downstream reporting and
    MLflow logging — which already branch on ``result.error``/``.breakdown``
    — handle this the same way, with no new special case.

    Args:
        name: Preconditioner config name.
        rhs: Right-hand side vector, for ``rhs_norm`` and placeholder shape.
        error: The construction failure message.

    Returns:
        CGComparisonResult: ``converged=False``, ``breakdown=True``, zero iterations.
    """
    zeros = _to_numpy(torch.zeros_like(rhs))
    return CGComparisonResult(
        x=zeros,
        converged=False,
        iterations=0,
        residual=float("inf"),
        residual_abs=float("inf"),
        residual_history_rel=[],
        residual_history_abs=[],
        preconditioner=name,
        initial_guess=zeros,
        exact_error=None,
        rhs_norm=float(torch.linalg.vector_norm(rhs)),
        breakdown=True,
        solve_device=ComputeDevice.CPU,
        error=f"Preconditioner failed: {error}",
        energy_error=EnergyErrorUnavailable("the preconditioner failed to build"),
    )


def _build_scheduled(
    service: PreconditionerService, matrix: torch.Tensor, cfg: PreconditionerConfig
) -> Preconditioner:
    """Construct, `.setup()` and schedule-wrap one preconditioner — the timed unit of a build."""
    return _schedule_preconditioner(cfg, matrix, service.create_preconditioner(matrix, cfg))


def _build_scheduled_and_bind(
    service: PreconditionerService,
    matrix: torch.Tensor,
    cfg: PreconditionerConfig,
    staged_inputs: tuple[np.ndarray, ...],
) -> Preconditioner:
    """Build one method and perform required conversion/binding in setup time."""
    scheduled = _build_scheduled(service, matrix, cfg)
    _bind_extra_inputs(scheduled, matrix, staged_inputs)
    return scheduled


def _build_with_fresh_memos(
    service: PreconditionerService,
    matrix: torch.Tensor,
    cfg: PreconditionerConfig,
    staged_inputs: tuple[np.ndarray, ...],
) -> Preconditioner:
    """Build one method with every torchalg memo cleared, so it pays its per-matrix memoized work.

    Timed repeats of one build share the matrix object, which keys torchalg's memos (the
    Jacobi damping estimate); without clearing, only the warm-up would pay for them.
    """
    with fresh_memos():
        return _build_scheduled_and_bind(service, matrix, cfg, staged_inputs)


@dataclass(frozen=True, slots=True)
class _MethodRun:
    """What stays fixed while one method executes over every matrix bundle.

    Attributes:
        method: The method being executed.
        service: Builds and preloads the method's preconditioner for each matrix.
        fit: What the method fitted once before its timed setups; a failed fit fails every
            matrix's setup with its error.
        params: Solver and timing parameters.
        device: The neural-model device: checkpoints load and workload memory is observed
            there, and a neural method's operands live there too
            (`_operand_device`). Every other method's operands stay on the CPU, so torchalg's
            placement in `solve_system` picks the device its solves run on.
        observer: Tracks the workload's peak memory across setup and solves.
        method_text: The method as its log lines name it.
        reference_target_rel: Relative residual every reference solve of the run must reach.
    """

    method: ResolvedMethod
    service: PreconditionerService
    fit: MethodFit
    params: SolverParams
    device: torch.device
    observer: WorkloadMemoryObserver
    method_text: str
    reference_target_rel: float


@dataclass(frozen=True, slots=True)
class MatrixBundleResult:
    """Everything one matrix contributed to a method's workload.

    Attributes:
        setup_event: The matrix's single setup, completed or failed.
        attempts: One solve attempt per right-hand side; empty when setup failed.
        diagnostics: Each system's solver (or stand-in breakdown) result.
        realizations: Facts read from the built preconditioner; empty when setup failed.
    """

    setup_event: MatrixSetupEvent
    attempts: tuple[SolveAttempt, ...]
    diagnostics: tuple[tuple[SystemId, CGComparisonResult], ...]
    realizations: tuple[SystemRealization, ...]


@dataclass(frozen=True, slots=True)
class _SetupTiming:
    """What a setup measured before failing (all zero when it failed before being timed)."""

    seconds: float = 0.0
    samples_seconds: tuple[float, ...] = ()
    peak_memory_bytes: int = 0


def _setup_failed(
    run: _MethodRun,
    bundle: MatrixWorkload,
    event_id: SetupEventId,
    *,
    error: Exception,
    dataset_text: str,
    timing: _SetupTiming,
) -> MatrixBundleResult:
    """Record a recoverable setup failure: one failed event and a breakdown for every system.

    Args:
        run: The method run the matrix belongs to.
        bundle: The matrix whose setup failed.
        event_id: Identity of the matrix's setup event.
        error: What failed.
        dataset_text: The dataset as log lines name it.
        timing: What the timed setup measured before failing.
    """
    logger.warning(
        "Recoverable setup failure for {} on comparison matrix set {}, matrix {}: {}: {}",
        run.method_text,
        dataset_text,
        int(bundle.matrix_id),
        type(error).__name__,
        error,
    )
    return MatrixBundleResult(
        setup_event=MatrixSetupEvent(
            event_id=event_id,
            dataset=bundle.dataset,
            matrix_id=bundle.matrix_id,
            method=run.method.name,
            setup_s=timing.seconds,
            samples_s=timing.samples_seconds,
            peak_memory=MeasuredPeakMemory(timing.peak_memory_bytes),
            outcome=SetupFailed(f"{type(error).__name__}: {error}"),
            setup_device=ComputeDevice(_operand_device(run).type),
            repeats=Unchecked(),
        ),
        attempts=(),
        diagnostics=tuple(
            (
                member.tag.system_id,
                _breakdown_result(
                    run.method.name,
                    rhs=torch.as_tensor(member.rhs),
                    error=f"setup failed: {error}",
                ),
            )
            for member in bundle.members
        ),
        realizations=(),
    )


def _reference_for(
    factored: PreparedReference, rhs: torch.Tensor, run: _MethodRun, where: str
) -> Reference:
    """One system's reference; a failed factorization was already reported for its matrix."""
    match factored:
        case ExactSolutionUnavailable():
            return factored
        case ReferenceSolver():
            reference = compute_reference_solution(
                factored, rhs, target_rel=run.reference_target_rel
            )
            if isinstance(reference, ExactSolutionUnavailable):
                logger.warning("Exact-error metrics skipped for {}: {}", where, reference.reason)
            return reference


def _solve_bundle(
    run: _MethodRun,
    bundle: MatrixWorkload,
    matrix: torch.Tensor,
    preconditioner: Preconditioner,
    setup_event: MatrixSetupEvent,
    dataset_text: str,
) -> MatrixBundleResult:
    """Solve every right-hand side of one matrix with its single built preconditioner."""
    method, params = run.method, run.params
    realizations = tuple(
        capture_system_realizations(preconditioner, PreconditionerName(method.name), bundle)
    )
    attempts: list[SolveAttempt] = []
    diagnostics: list[tuple[SystemId, CGComparisonResult]] = []
    # Factored from the stored matrix, not the method's `matrix`, so every method of this
    # matrix compares against the same x* whatever representation it solves with.
    factored = prepare_reference(bundle.matrix)
    where = (
        f"{run.method_text} on comparison matrix set {dataset_text}, matrix {int(bundle.matrix_id)}"
    )
    if isinstance(factored, ExactSolutionUnavailable):
        logger.warning("Exact-error metrics skipped for {}: {}", where, factored.reason)
    for member in bundle.members:
        rhs = torch.as_tensor(member.rhs).to(device=matrix.device, dtype=matrix.dtype)
        reference = _reference_for(factored, rhs, run, f"{where}, RHS {member.tag.rhs_ordinal}")
        result = solve_system(
            matrix,
            rhs,
            preconditioner,
            name=method.config.name,
            reference=reference,
            params=params,
        )
        release_device_memory()
        if isinstance(result.energy_error, EnergyErrorFailed):
            logger.warning(
                "Energy-norm error metrics skipped for {}, RHS {}: {}",
                where,
                member.tag.rhs_ordinal,
                result.energy_error.reason,
            )
        diagnostics.append((member.tag.system_id, result))
        solve_peak = result.solve_peak_memory_bytes
        if solve_peak is not None:
            run.observer.observe_operation(solve_peak)
        outcome = (
            SolveConverged(result.iterations, result.residual)
            if result.converged
            else SolveFailed(result.iterations, result.error or "solver did not converge")
        )
        if isinstance(outcome, SolveFailed):
            logger.warning(
                "Recoverable solve failure for {} on comparison matrix set {}, matrix {}, RHS {}: {}",
                run.method_text,
                dataset_text,
                int(bundle.matrix_id),
                member.tag.rhs_ordinal,
                outcome.reason,
            )
        attempts.append(
            SolveAttempt(
                setup_event_id=setup_event.event_id,
                system_id=member.tag.system_id,
                dataset=bundle.dataset,
                recipe=member.tag.recipe,
                matrix_id=bundle.matrix_id,
                rhs_ordinal=member.tag.rhs_ordinal,
                method=method.name,
                solve_s=result.solve_time_seconds or 0.0,
                samples_s=result.solve_time_samples,
                peak_memory=(
                    MeasuredPeakMemory(solve_peak)
                    if solve_peak is not None
                    else UnknownPeakMemory()
                ),
                outcome=outcome,
                residual=result.true_residual,
                exact_reference=result.exact_reference,
                solve_device=result.solve_device,
                repeats=result.timing_agreement,
            )
        )
        del rhs, reference
    return MatrixBundleResult(
        setup_event=setup_event,
        attempts=tuple(attempts),
        diagnostics=tuple(diagnostics),
        realizations=realizations,
    )


def _setup_event_id(run: _MethodRun, bundle: MatrixWorkload) -> SetupEventId:
    return SetupEventId(f"{run.method.name}:{bundle.dataset}:{int(bundle.matrix_id)}")


def _time_setup(
    run: _MethodRun,
    bundle: MatrixWorkload,
    matrix: torch.Tensor,
    build: Callable[[], Preconditioner],
    policy: TimingRepeatPolicy,
) -> TimedRuns[Preconditioner] | FailedTimedRuns:
    """Time one build under ``policy``, fingerprinting what each repeat built."""
    name = PreconditionerName(run.method.name)
    return repeat_timed_outcome(
        build,
        policy,
        device=matrix.device,
        fingerprint=lambda built: setup_fingerprint(built, name, bundle),
    )


def _execute_on_device(
    run: _MethodRun, bundle: MatrixWorkload, matrix: torch.Tensor, dataset_text: str
) -> MatrixBundleResult:
    """Build the method once for ``matrix`` (timed), then solve every right-hand side."""
    method = run.method
    staged_inputs = _load_extra_inputs(bundle.matrix_path, bundle.matrix_index)
    event_id = _setup_event_id(run, bundle)
    try:
        run.service.preload(matrix, method.config)
    except Exception as exc:
        # Preload runs no numerics: it loads a checkpoint and stages fit data. Only a model that
        # does not fit on the device is the method's setup failure; a `ValueError` here is a bad
        # input or a bug, so `is_compute_failure` would be too broad.
        if not is_out_of_memory(exc):
            raise
        return _setup_failed(
            run, bundle, event_id, error=exc, dataset_text=dataset_text, timing=_SetupTiming()
        )
    setup_config = setup_config_for_matrix(method.config, bundle.dataset, bundle.matrix_id)
    # Warm-memo timing first, so its build is released before the fresh build that feeds the
    # solves exists; `fresh_memos()` clears the memos on entry, so the fresh timing does not
    # depend on this order. Its warm-up is at least one execution: with none, the first warm
    # sample would pay the memo miss and the median would no longer be the memoized-free time.
    # Its agreement is unused: `repeat_timed_outcome` already logs a `Diverged` warning, and
    # only the fresh agreement is stored.
    warm_setup = _time_setup(
        run,
        bundle,
        matrix,
        lambda: _build_scheduled_and_bind(run.service, matrix, setup_config, staged_inputs),
        replace(run.params.timing, warmup=max(MIN_WARM_MEMO_WARMUP, run.params.timing.warmup)),
    )
    run.observer.observe_operation(warm_setup.peak_memory_bytes)
    if isinstance(warm_setup, FailedTimedRuns):
        return _setup_failed(
            run,
            bundle,
            event_id,
            error=warm_setup.error,
            dataset_text=dataset_text,
            timing=_SetupTiming(
                warm_setup.seconds, warm_setup.samples_seconds, warm_setup.peak_memory_bytes
            ),
        )
    outcome = SetupCompleted(
        memo_warm_s=warm_setup.seconds, memo_warm_samples_s=warm_setup.samples_seconds
    )
    del warm_setup
    release_device_memory()
    timed_setup = _time_setup(
        run,
        bundle,
        matrix,
        lambda: _build_with_fresh_memos(run.service, matrix, setup_config, staged_inputs),
        run.params.timing,
    )
    run.observer.observe_operation(timed_setup.peak_memory_bytes)
    if isinstance(timed_setup, FailedTimedRuns):
        return _setup_failed(
            run,
            bundle,
            event_id,
            error=timed_setup.error,
            dataset_text=dataset_text,
            timing=_SetupTiming(
                timed_setup.seconds, timed_setup.samples_seconds, timed_setup.peak_memory_bytes
            ),
        )
    setup_event = MatrixSetupEvent(
        event_id=event_id,
        dataset=bundle.dataset,
        matrix_id=bundle.matrix_id,
        method=method.name,
        setup_s=timed_setup.seconds,
        samples_s=timed_setup.samples_seconds,
        peak_memory=MeasuredPeakMemory(timed_setup.peak_memory_bytes),
        outcome=outcome,
        setup_device=ComputeDevice(matrix.device.type),
        repeats=timed_setup.agreement,
    )
    return _solve_bundle(run, bundle, matrix, timed_setup.value, setup_event, dataset_text)


def _operand_device(run: _MethodRun) -> torch.device:
    """Where a method's matrix and right-hand sides are staged before its setup.

    A neural preconditioner binds the matrix as a model input and feeds it to the model on
    every apply, so its operands stay on the model device (torchalg then keeps an
    accelerator-resident solve there); staged on the CPU, each apply would copy the dense
    matrix to the model. Every other method's operands stay on the CPU, where torchalg's
    cost-based placement decides the solve device.
    """
    if run.method.config.type is PreconditionerType.NEURAL:
        return run.device
    return _CPU


def _execute_matrix_bundle(
    run: _MethodRun, bundle: MatrixWorkload, dataset_text: str
) -> MatrixBundleResult:
    """Execute one matrix and release all device state on every exit path.

    Realized facts are read from the built preconditioner right after its one setup and
    returned as plain values; only those outlive the release below. A method whose fit failed
    records that failure as the matrix's setup failure without building anything.
    """
    match run.fit:
        case MethodFitFailed(error=error):
            return _setup_failed(
                run,
                bundle,
                _setup_event_id(run, bundle),
                error=error,
                dataset_text=dataset_text,
                timing=_SetupTiming(),
            )
        case NoMethodFit() | FittedPOD() | FittedLocalSA():
            pass
    try:
        matrix = bundle.matrix.to(_operand_device(run))
        # TODO(investigate): neural methods get a dense matrix for setup *and* solve. The
        # predictor needs dense input, but PCG's own `A @ p` does not have to be dense.
        # Until settled: neural solve-only time includes an O(n^2) matvec where classical
        # methods pay O(nnz), and the `to_dense()` below is not timed. The type set repeats
        # `_DENSIFY_FOR_CSR` in composition/preconditioners/builders.py.
        if run.method.config.type in {PreconditionerType.NEURAL, PreconditionerType.NEURAL_AMG}:
            matrix = matrix.to_dense() if matrix.layout is torch.sparse_csr else matrix
        try:
            return _execute_on_device(run, bundle, matrix, dataset_text)
        finally:
            del matrix
    finally:
        release_device_memory()


def execute_method_workload(
    method: ResolvedMethod,
    bundles: Iterable[MatrixWorkload],
    *,
    fit: MethodFit,
    prepared: PreparedMethodPresentation,
    origin: MethodDataOrigin,
    datasets: Mapping[DatasetId, DatasetPresentation],
    params: SolverParams,
    settings: NeurallsSettings,
    device: torch.device,
) -> CompletedMethodWorkload:
    """Execute one method over matrix bundles on ``device``, keeping matrix state RHS-local.

    Dataset/checkpoint reads, reference solves, and reporting are outside the
    setup/solve timers.  ``fit`` is the method's coarse space, fitted and measured once by
    the caller (`_method_fit.fit_method`) before this runs, so no timed setup pays for it; it
    is recorded as the method's offline fit.  Each matrix receives one fresh prepared method
    object; sibling RHS solves share that exact object.  The method-owned checkpoint store spans matrices and is released
    before this function returns.

    Facts read from each built preconditioner right after its one setup are kept with
    ``prepared``, which must belong to ``method``; a method whose every setup failed keeps
    none. ``datasets`` are what its log lines call each dataset, in the catalog's notation: the
    case's notation belongs to the report.
    """
    if prepared.method_id != method.name:
        raise ValueError(
            f"prepared presentation belongs to method {prepared.method_id!r}, not {method.name!r}"
        )
    observer = WorkloadMemoryObserver.start(device)
    planned_list: list[SystemTag] = []
    setup_events: list[MatrixSetupEvent] = []
    attempts: list[SolveAttempt] = []
    diagnostics: list[tuple[SystemId, CGComparisonResult]] = []
    realizations: list[SystemRealization] = []
    method_text = render_method_label(prepared.configured, _LOG_NOTATION)
    target = reference_target(params.rtol, params.reference_precision_margin)
    if target.is_clamped:
        logger.warning(
            "Reference precision margin {:.1e} would ask below float64 machine precision at "
            "rtol={:.1e}; the reference solves of {} target {:.1e} relative residual instead.",
            params.reference_precision_margin,
            params.rtol,
            method_text,
            target.applied_rel,
        )

    runnable = RunnableMethod(method.config, origin)
    with CheckpointStore() as checkpoints:
        run = _MethodRun(
            method=method,
            service=PreconditionerService(
                FS_FIT_DATA,
                CheckpointLoaders.dlkit(device),
                checkpoints=checkpoints,
                coarse_space=fitted_coarse_space(fit),
                trained=runnable.trained_checkpoints(settings),
            ),
            fit=fit,
            params=params,
            device=device,
            observer=observer,
            method_text=method_text,
            reference_target_rel=target.applied_rel,
        )
        for bundle in bundles:
            planned_list.extend(member.tag for member in bundle.members)
            result = _execute_matrix_bundle(
                run, bundle, render_dataset_label(datasets[bundle.dataset], _LOG_NOTATION)
            )
            setup_events.append(result.setup_event)
            attempts.extend(result.attempts)
            diagnostics.extend(result.diagnostics)
            realizations.extend(result.realizations)
            del bundle

    method_config = runnable.identity()
    return CompletedMethodWorkload(
        method=PreconditionerName(method.name),
        planned=tuple(planned_list),
        setup_events=tuple(setup_events),
        solve_attempts=tuple(attempts),
        diagnostics=tuple(diagnostics),
        offline_fit=_offline_fit(origin, fit),
        workload_peak_memory=MeasuredPeakMemory(observer.finish()),
        config_digest=method_config_digest(method_config),
        method_config=method_config,
        presentation=ExecutedMethod(prepared, tuple(realizations)),
        data_evidence=origin_evidence(origin),
        plot_styles={
            str(method.name): PreconditionerPlotStyle(
                presentation=prepared,
                family=preconditioner_family(method.config),
                color_key=pod_color_key(method.config),
            )
        },
    )


def _offline_fit(origin: MethodDataOrigin, fit: MethodFit) -> FitStage:
    """The method's offline fit stage: its trainings' recorded wall times, else its inline fit."""
    match origin:
        case CheckpointBased() as trained:
            return trained.fit_cost()
        case NoFitData() | InlineFit():
            return fit_cost(fit)
        case unreachable:
            assert_never(unreachable)
