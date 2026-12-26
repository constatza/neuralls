"""Execute the one method of a prepared compare unit and persist its workload."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonBatch,
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_schedule import (
    MatrixGroup,
    MethodSchedule,
    load_matrix_workloads,
    method_major_schedule,
)
from neuralls.composition.comparison._method_fit import fit_method, needs_fit_device
from neuralls.composition.comparison._preconditioner_setup import RealizedFactCaptureError
from neuralls.composition.comparison.comparison_run import execute_method_workload
from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    MatrixWorkload,
    ResolvedMethod,
)
from neuralls.composition.comparison.recipes import system_tag
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.preconditioners.default_services import FS_FIT_DATA
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.ports import BenchmarkMethodSink
from neuralls.domain.solver.reporting.aggregation import summarize_method_workload
from neuralls.platform.storage.dataset_hold import DatasetHold
from neuralls.shared.device import fit_torch_device, release_device_memory
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName, SystemId
from neuralls.shared.workflow_failures import WorkflowFailureSink


@dataclass(frozen=True, slots=True)
class MethodSinks:
    """Where one method's results go: its reduced workload and its blocking failure.

    Attributes:
        results: Persists the reduced workload.
        failures: Records the failure that stopped the method.
    """

    results: BenchmarkMethodSink
    failures: WorkflowFailureSink


class UnitMethodCountError(ValueError):
    """A compare unit whose systems solve with other than exactly one method.

    Attributes:
        methods: The methods its systems solve with.
    """

    def __init__(self, methods: tuple[PreconditionerName, ...]) -> None:
        self.methods = methods
        super().__init__(
            f"A compare unit solves with exactly one method; its systems solve with {methods}."
        )


METHOD_FAILURES = (RealizedFactCaptureError,)
"""Errors that are the method's own result, each carrying where it failed (``context``).

A setup, a solve or a fit that fails is already an event of the workload, not an error. What
remains is a compute failure (`is_compute_failure`) while the built preconditioner reports its
realized facts. An unreadable input or a bug is never here: it raises, and a rerun runs the
method again."""


class MethodExecutionFailed(Exception):
    """The method stopped at a failure of its own, already recorded into its failure sink.

    Attributes:
        method: The method.
    """

    def __init__(self, method: PreconditionerName) -> None:
        self.method = method
        super().__init__(f"Method '{method}' stopped at a blocking failure.")


class MatrixInputError(Exception):
    """A matrix's systems could not be read; the cause is the reading error.

    An unreadable input says nothing about the method, so it is never the method's
    ``[failed]`` outcome: it raises, and a rerun reads the input again.

    Attributes:
        dataset: The matrix set the matrix belongs to.
        matrix_id: The matrix.
    """

    def __init__(self, dataset: DatasetId, matrix_id: MatrixId) -> None:
        self.dataset = dataset
        self.matrix_id = matrix_id
        super().__init__(f"Matrix {int(matrix_id)} of matrix set '{dataset}' could not be read.")


def _read_matrix_workloads(matrices: Sequence[MatrixGroup]) -> Iterator[MatrixWorkload]:
    """Read one matrix at a time, as the method reaches it, naming a matrix that fails."""
    for (dataset, matrix_id), systems in matrices:
        try:
            bundle = next(iter(load_matrix_workloads((((dataset, matrix_id), systems),))))
        except Exception as exc:
            raise MatrixInputError(dataset, matrix_id) from exc
        yield bundle


def _single_method(
    schedule: MethodSchedule,
) -> tuple[ResolvedMethod, tuple[MatrixGroup, ...]]:
    """The schedule's one method and its matrices.

    Raises:
        UnitMethodCountError: The schedule holds no method or several.
    """
    match schedule:
        case ((method, matrices),):
            return method, matrices
        case _:
            raise UnitMethodCountError(tuple(method.name for method, _ in schedule))


def execute_unit(
    batch: PreparedComparisonBatch,
    *,
    sinks: MethodSinks,
    hold: DatasetHold,
    device: torch.device,
    fit_device: torch.device,
) -> CompletedMethodWorkload:
    """Execute the unit's one method over its systems, then persist the reduced workload.

    ``device`` is the one compute device the method runs and is measured on; ``fit_device``
    is where a coarse space is fitted and measured (see `batch_fit_device`).

    The coarse space is fitted first, outside any failure handling: a fit's compute failure is
    already data (`MethodFitFailed`, every matrix's setup failure), so whatever else the fit
    raises is an input or a bug. Only a `METHOD_FAILURES` error while the method executes is
    its result: it is recorded into ``sinks.failures`` with its own context and raised as
    `MethodExecutionFailed`. Every other error raises as it is and records nothing, so no
    outcome claims a result a rerun could change. ``hold`` is checked before either sink
    writes: a method that ran on a dataset another run replaced has neither completed nor
    failed.

    Raises:
        UnitMethodCountError: The unit's systems solve with other than exactly one method.
        MatrixInputError: A matrix's systems could not be read.
        DatasetChangedError: A dataset was generated again while the method ran.
        MethodExecutionFailed: The method stopped before its workload was complete.
    """
    method, matrices = _single_method(method_major_schedule(batch.items))
    # Every system prepared an equal presentation of the method and one origin of it: the
    # schedule rejects differing origins or method membership.
    first = matrices[0][1][0]
    params = first.cfg.general.params
    datasets = batch_dataset_presentations(batch.items)
    fit = fit_method(
        method.config,
        fit_data=FS_FIT_DATA,
        splits=FS_SPLIT_STORE,
        device=fit_device,
        policy=params.timing,
    )
    try:
        workload = execute_method_workload(
            method,
            _read_matrix_workloads(matrices),
            fit=fit,
            prepared=first.presentation.method(method.name),
            origin=first.origins_by_method[method.name],
            datasets=datasets,
            params=params,
            settings=first.settings,
            device=device,
        )
    except METHOD_FAILURES as exc:
        hold.require_all_unchanged()
        sinks.failures.record(exc.context, exc)
        raise MethodExecutionFailed(method.name) from exc
    finally:
        release_device_memory()
    summary = summarize_method_workload(
        workload.method,
        workload.planned,
        workload.setup_events,
        workload.solve_attempts,
        workload.workload_peak_memory,
    )
    hold.require_all_unchanged()
    sinks.results.record_method(workload, summary)
    return workload


def batch_fit_device(
    batch: PreparedComparisonBatch, *, solver_device: torch.device
) -> torch.device:
    """The device the unit's coarse space is fitted on, resolved once before the method runs.

    The coarse spaces are POD bases and learned local prolongators. A unit without a fitting
    method has no use for one and gets ``solver_device``, so a configured CUDA fit device that
    is missing never blocks it. Raises `FitDeviceUnavailable` when CUDA is requested but not
    visible, before the method has run.
    """
    requested = {
        item.cfg.general.params.fit_device
        for item in batch.items
        if any(needs_fit_device(config) for config in item.specs)
    }
    if not requested:
        return solver_device
    if len(requested) > 1:
        raise ValueError("every fitting method of a unit must share one fit device")
    (fit_device,) = requested
    return fit_torch_device(fit_device)


def batch_dataset_presentations(
    executions: Sequence[PreparedComparisonExecution],
) -> dict[DatasetId, DatasetPresentation]:
    """The presentation of each matrix dataset the unit runs on, from its manifest."""
    datasets: dict[DatasetId, DatasetPresentation] = {}
    for item in executions:
        dataset = DatasetId(item.entry.matrix_dataset)
        presented = item.presentation.scope.dataset
        if datasets.setdefault(dataset, presented) != presented:
            raise ValueError("one dataset must have one scientific presentation in a unit")
    return datasets


def batch_solver_timing_contexts(
    executions: Sequence[PreparedComparisonExecution],
) -> Mapping[SystemId, SolverTimingContext]:
    """The solver and timing settings each planned system ran under, for figure metadata."""
    contexts: dict[SystemId, SolverTimingContext] = {}
    for item in executions:
        params = item.cfg.general.params
        contexts[SystemId(str(system_tag(item.planned).system_id))] = SolverTimingContext(
            rtol=params.rtol,
            atol=params.atol,
            max_iterations=params.max_iterations,
            stopping_criterion=params.stopping_criterion,
            m_max=params.m_max,
            reference_precision_margin=params.reference_precision_margin,
            timing_repeats=params.timing.repeats,
            timing_warmup=params.timing.warmup,
            timing_statistic=params.timing.statistic.value,
            system_scaling=item.cfg.general.data.system_scaling,
            rhs_scaling=item.cfg.general.data.rhs_scaling,
        )
    return contexts
