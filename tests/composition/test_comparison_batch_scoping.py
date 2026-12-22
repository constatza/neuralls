"""Compare-unit execution: matrix order, memory release, fit device and failure scope."""

from __future__ import annotations

import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from neuralls.composition.assignments import (
    comparison_execute,
    comparison_schedule,
)
from neuralls.composition.assignments.comparison_execute import (
    MatrixInputError,
    MethodExecutionFailed,
    MethodSinks,
    UnitMethodCountError,
    batch_fit_device,
    execute_unit,
)
from neuralls.composition.comparison._preconditioner_setup import RealizedFactCaptureError
from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    MatrixWorkload,
    ResolvedMethod,
)
from neuralls.domain.presentation.methods import (
    ExecutedMethod,
    MethodPresentationCandidate,
    PreparedMethodPresentation,
    StandaloneMethodPresentation,
    UnvalidatedComparisonPresentation,
)
from neuralls.domain.presentation.planner import prepare_presentations
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.domain.solver.models.benchmark_events import MeasuredPeakMemory
from neuralls.domain.solver.models.cost import NotApplicable
from neuralls.domain.solver.models.workload import MethodWorkload, MethodWorkloadSummary
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.comparison import GaussianRhsSourceModel
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.device import FitDeviceUnavailable
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.types import (
    DatasetId,
    FitDeviceSetting,
    MatrixId,
    NoFitDataEvidence,
    PreconditionerName,
)
from neuralls.shared.workflow_failures import (
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
)
from tests.composition.workload_support import prepared_batch_of, prepared_system_stub
from tests.loaders_support import CPU
from tests.presentation_support import PreparedMethodFactory


def test_matrix_loader_releases_prepared_system_before_next_matrix_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The producer helper must not retain its prior prepared system at ``next()``."""
    first = prepared_system_stub("ds", 0, "r0")
    second = prepared_system_stub("ds", 1, "r1")
    for system, matrix_id in ((first, 0), (second, 1)):
        system.cfg.general.data.matrix_path = Path("workspace") / f"matrix-{matrix_id}"
        system.cfg.general.data.matrix_index = 0
        system.cfg.general.data.require_non_residual_rhs = True
        system.cfg.general.data.selection_seed = None
        system.cfg.general.data.rhs_source_kind = "gaussian"
        system.cfg.general.data.rhs_source_params = {}
        system.entry.rhs_source = GaussianRhsSourceModel()
        system.planned.entry = system.entry
        system.planned.matrix.matrix_id = MatrixId(matrix_id)
        system.planned.rhs_ordinal = 0
        system.specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]

    prepared_refs: list[weakref.ReferenceType[object]] = []
    load_count = 0

    class PreparedSystem:
        def __init__(self) -> None:
            self.matrix = torch.eye(2)
            self.rhs = torch.ones(2)

    def resolve(**_: object) -> object:
        nonlocal load_count
        load_count += 1
        if load_count == 2:
            assert prepared_refs[0]() is None
        return object()

    def prepare(*_: object) -> PreparedSystem:
        prepared = PreparedSystem()
        prepared_refs.append(weakref.ref(prepared))
        return prepared

    monkeypatch.setattr(comparison_schedule, "resolve_comparison_input", resolve)
    monkeypatch.setattr(comparison_schedule, "prepare_resolved_linear_system", prepare)
    matrices = (
        ((DatasetId("ds"), MatrixId(0)), (first,)),
        ((DatasetId("ds"), MatrixId(1)), (second,)),
    )
    bundles = comparison_schedule.load_matrix_workloads(matrices)

    first_bundle = next(bundles)
    assert prepared_refs[0]() is None
    second_bundle = next(bundles)
    assert first_bundle.matrix.shape == second_bundle.matrix.shape


def _completed(
    name: PreconditionerName, prepared: PreparedMethodPresentation
) -> CompletedMethodWorkload:
    """An empty completed workload of ``name``."""
    return CompletedMethodWorkload(
        method=name,
        planned=(),
        setup_events=(),
        solve_attempts=(),
        diagnostics=(),
        offline_fit=NotApplicable(),
        workload_peak_memory=MeasuredPeakMemory(0),
        config_digest="sha256:" + "0" * 64,
        method_config={"name": str(name)},
        data_evidence=NoFitDataEvidence(),
        presentation=ExecutedMethod(prepared, ()),
    )


@dataclass(slots=True)
class _RecordingSinks:
    """In-memory method sinks that log persistence into the event list."""

    events: list[str]
    failures: list[tuple[ComparisonMatrixFailureContext, Exception]] = field(default_factory=list)

    def record_method(self, workload: MethodWorkload, summary: MethodWorkloadSummary) -> None:
        del workload, summary
        self.events.append("persist")

    def record(self, context: ComparisonMatrixFailureContext, exc: Exception) -> None:
        self.failures.append((context, exc))

    def sinks(self) -> MethodSinks:
        return MethodSinks(results=self, failures=self)


@pytest.fixture
def recording() -> _RecordingSinks:
    return _RecordingSinks([])


@pytest.fixture
def events(
    monkeypatch: pytest.MonkeyPatch,
    prepared_method: PreparedMethodFactory,
    recording: _RecordingSinks,
) -> list[str]:
    """Stub execution to log each method's matrices into ``recording.events``."""
    recorded = recording.events
    monkeypatch.setattr(comparison_execute, "release_device_memory", lambda: None)
    monkeypatch.setattr(
        comparison_execute,
        "load_matrix_workloads",
        lambda matrices: tuple(matrix for matrix, _ in matrices),
    )

    def execute(
        method: ResolvedMethod,
        bundles: Sequence[tuple[object, MatrixId]],
        **kwargs: object,
    ) -> CompletedMethodWorkload:
        del kwargs
        name = method.name
        recorded.append(f"method:{name}")
        recorded.extend(f"matrix:{name}:{int(matrix_id)}" for _, matrix_id in bundles)
        recorded.append(f"release:{name}")
        return _completed(name, prepared_method(str(name)))

    monkeypatch.setattr(comparison_execute, "execute_method_workload", execute)
    return recorded


def _systems(specs: list[StandardPreconditionerConfig]) -> list[MagicMock]:
    pending = [
        prepared_system_stub("a", 0, "a-0-0"),
        prepared_system_stub("a", 0, "a-0-1"),
        prepared_system_stub("a", 1, "a-1-0"),
        prepared_system_stub("b", 0, "b-0-0"),
    ]
    for system in pending:
        system.specs = specs
    return pending


def test_a_unit_runs_all_its_matrices_then_releases_then_persists(
    events: list[str], recording: _RecordingSinks
) -> None:
    pending = _systems([StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)])

    workload = execute_unit(
        prepared_batch_of(pending), sinks=recording.sinks(), device=CPU, fit_device=CPU
    )

    assert workload.method == PreconditionerName("identity")
    assert events == [
        "method:identity",
        "matrix:identity:0",
        "matrix:identity:1",
        "matrix:identity:0",
        "release:identity",
        "persist",
    ]
    assert recording.failures == []


def test_a_unit_of_two_methods_is_refused_before_it_runs(
    events: list[str], recording: _RecordingSinks
) -> None:
    pending = _systems(
        [
            StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
            StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
        ]
    )

    with pytest.raises(UnitMethodCountError) as refused:
        execute_unit(
            prepared_batch_of(pending), sinks=recording.sinks(), device=CPU, fit_device=CPU
        )

    assert refused.value.methods == (PreconditionerName("identity"), PreconditionerName("jacobi"))
    assert events == []


@pytest.mark.parametrize("fits_pod", [True, False], ids=["pod-fit", "no-pod-fit"])
def test_an_unavailable_cuda_fit_device_blocks_only_a_batch_that_fits_a_pod_basis(
    monkeypatch: pytest.MonkeyPatch, fits_pod: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    system = prepared_system_stub("a", 0)
    system.cfg.general.params = replace(system.cfg.general.params, fit_device=FitDeviceSetting.CUDA)
    system.specs = [
        AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=Path("pod"), rank=2))
        if fits_pod
        else StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    ]

    if fits_pod:
        with pytest.raises(FitDeviceUnavailable) as refused:
            batch_fit_device(prepared_batch_of([system]), solver_device=CPU)
        assert refused.value.requested is FitDeviceSetting.CUDA
    else:
        assert batch_fit_device(prepared_batch_of([system]), solver_device=CPU) == CPU


MATRIX_FAILURE = ComparisonMatrixFailureContext(
    phase=ComparisonMatrixPhase.REALIZED_FACT_CAPTURE,
    method=PreconditionerName("identity"),
    dataset=DatasetId("a"),
    matrix_id=MatrixId(0),
)


@pytest.mark.parametrize(
    ("original", "recorded"),
    [
        (RealizedFactCaptureError(MATRIX_FAILURE, RuntimeError("no facts")), True),
        (RuntimeError("bug"), False),
    ],
    ids=["method-failure", "other-error"],
)
def test_only_a_method_failure_is_recorded_with_its_own_context_and_nothing_is_persisted(
    events: list[str],
    recording: _RecordingSinks,
    monkeypatch: pytest.MonkeyPatch,
    original: Exception,
    recorded: bool,
) -> None:
    pending = [prepared_system_stub("a", 0, "a-0-0")]
    pending[0].specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]
    monkeypatch.setattr(
        comparison_execute, "execute_method_workload", MagicMock(side_effect=original)
    )

    with pytest.raises(Exception) as raised:
        execute_unit(
            prepared_batch_of(pending), sinks=recording.sinks(), device=CPU, fit_device=CPU
        )

    assert events == []
    if recorded:
        assert isinstance(raised.value, MethodExecutionFailed)
        assert raised.value.method == PreconditionerName("identity")
        assert raised.value.__cause__ is original
        assert recording.failures == [(MATRIX_FAILURE, original)]
    else:
        assert raised.value is original
        assert recording.failures == []


@pytest.mark.parametrize(
    "original", [RuntimeError("matrix input broke"), OSError("disk gone")], ids=["error", "os"]
)
def test_an_unreadable_matrix_raises_with_its_matrix_and_records_nothing(
    monkeypatch: pytest.MonkeyPatch, recording: _RecordingSinks, original: Exception
) -> None:
    pending = [prepared_system_stub("dataset-a", 7, "system-7")]
    pending[0].specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]
    monkeypatch.setattr(
        comparison_schedule, "_load_one_matrix_workload", MagicMock(side_effect=original)
    )
    monkeypatch.setattr(comparison_execute, "release_device_memory", lambda: None)

    def consume_bundles(
        method: ResolvedMethod, bundles: Iterable[MatrixWorkload], **kwargs: object
    ) -> CompletedMethodWorkload:
        del method, kwargs
        tuple(bundles)
        raise AssertionError("the matrix load should fail first")

    monkeypatch.setattr(comparison_execute, "execute_method_workload", consume_bundles)

    with pytest.raises(MatrixInputError) as raised:
        execute_unit(
            prepared_batch_of(pending), sinks=recording.sinks(), device=CPU, fit_device=CPU
        )

    assert (raised.value.dataset, raised.value.matrix_id) == (DatasetId("dataset-a"), MatrixId(7))
    assert raised.value.__cause__ is original
    assert recording.failures == []
    assert recording.events == []


def test_the_unit_forwards_the_presentation_of_its_own_method(
    recording: _RecordingSinks,
    monkeypatch: pytest.MonkeyPatch,
    dataset_presentation: DatasetPresentation,
) -> None:
    cohort = prepare_presentations(
        UnvalidatedComparisonPresentation(
            methods=(
                MethodPresentationCandidate(
                    PreconditionerName("jacobi"),
                    StandaloneMethodPresentation(ScientificDescription("Jacobi")),
                ),
            ),
            scope=ComparisonScopePresentation(dataset_presentation),
        )
    )
    system = prepared_system_stub("a", 0, "a-0-0")
    system.specs = [StandardPreconditionerConfig(type=PreconditionerType.JACOBI)]
    system.__dict__["presentation"] = cohort
    forwarded: list[PreparedMethodPresentation] = []

    def execute(
        method: ResolvedMethod,
        bundles: object,
        *,
        prepared: PreparedMethodPresentation,
        **_: object,
    ) -> CompletedMethodWorkload:
        del bundles
        forwarded.append(prepared)
        return _completed(method.name, prepared)

    monkeypatch.setattr(comparison_execute, "execute_method_workload", execute)

    execute_unit(prepared_batch_of([system]), sinks=recording.sinks(), device=CPU, fit_device=CPU)

    assert forwarded == [cohort.method(PreconditionerName("jacobi"))]
