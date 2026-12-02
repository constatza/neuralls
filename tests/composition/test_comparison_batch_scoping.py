"""Batch-level lifetimes: one device warm-up, bounded caches, and one shared lease manager."""

from __future__ import annotations

import weakref
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from inspect import isgeneratorfunction
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from mlflow.tracking import MlflowClient

from neuralls.composition.assignments import (
    comparison_batch,
    comparison_execute,
    comparison_prepare,
    comparison_schedule,
)
from neuralls.composition.assignments.comparison_execute import (
    batch_fit_device,
    execute_all,
)
from neuralls.composition.assignments.comparison_prepare import (
    prepare_comparison_entry,
)
from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonBatch,
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
)
from neuralls.composition.assignments.comparison_schedule import (
    method_major_schedule,
)
from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    NoFitData,
    TrainingDataUnavailable,
)
from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    MatrixWorkload,
    ResolvedMethod,
)
from neuralls.domain.identity import StageIdentity
from neuralls.domain.presentation.methods import (
    ExecutedMethod,
    MethodPresentationCandidate,
    PreparedMethodPresentation,
    StandaloneMethodPresentation,
    UnvalidatedComparisonPresentation,
)
from neuralls.domain.presentation.planner import prepare_presentations
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.run_names import NamedRun
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.domain.solver.models import MeasuredPeakMemory
from neuralls.domain.solver.models.config import SolverParams
from neuralls.domain.solver.models.cost import NO_OFFLINE_COST
from neuralls.domain.solver.models.workload import MethodWorkload, MethodWorkloadSummary
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.comparison import GaussianRhsSourceModel
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.tracking.run_names import run_name_text
from neuralls.shared.device import FitDeviceUnavailable
from neuralls.shared.digest import canonical_digest
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling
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
    ComparisonMethodFailureContext,
    WorkflowFailureContext,
)
from tests.fakes.comparison_runs import (
    RecordedFailures,
    RecordedMethodRun,
    RecordedSession,
)
from tests.loaders_support import CPU
from tests.presentation_support import NO_DATASET_READS, PreparedMethodFactory
from tests.solver_support import SINGLE_TIMED_RUN


def _system(dataset: str, matrix: int, entry_id: str = "system") -> MagicMock:
    system = MagicMock(spec=PreparedComparisonExecution)
    system.entry = MagicMock()
    system.planned = MagicMock()
    system.entry.matrix_dataset = dataset
    system.entry.id = entry_id
    system.planned.matrix.matrix_id = MatrixId(matrix)
    system.__dict__["resolved"] = MagicMock()
    system.resolved.checkpoint_digests = {}
    system.origins_by_method = {"identity": NoFitData(), "jacobi": NoFitData()}
    system.__dict__["cfg"] = MagicMock()
    system.cfg.general.params = SolverParams(
        rtol=1e-6,
        atol=1e-10,
        max_iterations=20,
        stopping_criterion="residual_norm",
        m_max=5,
        timing=SINGLE_TIMED_RUN,
    )
    system.cfg.general.data.system_scaling = GershgorinScaling()
    system.cfg.general.data.rhs_scaling = RhsScaling.NONE
    system.__dict__["settings"] = MagicMock()
    system.cfg.notation_policy = NotationPolicy.default()
    system.__dict__["presentation"] = MagicMock()
    system.presentation.method.side_effect = lambda name: PreparedMethodPresentation(
        PreconditionerName(name),
        StandaloneMethodPresentation(ScientificDescription("Jacobi")),
        (),
    )
    system.__dict__["identity"] = StageIdentity.build(
        "comparison", {"entry": canonical_digest(entry_id)}
    )
    return system


def _batch(systems: list[MagicMock]) -> PreparedComparisonBatch:
    """Wrap fake prepared executions in the batch type execution requires."""
    return PreparedComparisonBatch(
        items=tuple(systems),
        planned=tuple(system.planned for system in systems),
        split_records=(),
    )


def test_method_major_schedule_nests_matrix_and_rhs_in_plan_order() -> None:
    identity = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    jacobi = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    pending = [
        _system("ds", 1, "m1-r0"),
        _system("ds", 1, "m1-r1"),
        _system("ds", 2, "m2-r0"),
        _system("ds", 2, "m2-r1"),
    ]
    for system in pending:
        system.resolved.specs = [identity, jacobi]

    schedule = method_major_schedule(pending)
    trace = [
        (method.name, matrix_id, tuple(system.entry.id for system in systems))
        for method, matrices in schedule
        for (_, matrix_id), systems in matrices
    ]

    assert trace == [
        ("identity", MatrixId(1), ("m1-r0", "m1-r1")),
        ("identity", MatrixId(2), ("m2-r0", "m2-r1")),
        ("jacobi", MatrixId(1), ("m1-r0", "m1-r1")),
        ("jacobi", MatrixId(2), ("m2-r0", "m2-r1")),
    ]


def test_method_schedule_does_not_share_same_name_with_different_identity() -> None:
    first = _system("a", 0, "a-0")
    second = _system("b", 0, "b-0")
    first.resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.JACOBI)]
    second.resolved.specs = [
        StandardPreconditionerConfig(type=PreconditionerType.JACOBI, start_iter=5)
    ]

    with pytest.raises(ValueError):
        method_major_schedule((first, second))


def test_method_schedule_ignores_checkpoint_lease_paths_but_checks_training_runs() -> None:
    first = _system("ds", 0, "r0")
    second = _system("ds", 0, "r1")
    at_a = NeuralPreconditionerConfig(
        assignment="pod-run",
        resolved_checkpoint_path=Path("tmp/a/model.ckpt"),
        resolved_run_id="run-one",
    )
    at_b = NeuralPreconditionerConfig(
        assignment="pod-run",
        resolved_checkpoint_path=Path("tmp/b/model.ckpt"),
        resolved_run_id="run-one",
    )
    for system, config in ((first, at_a), (second, at_b)):
        system.resolved.specs = [config]
        system.resolved.checkpoint_digests = {"0:ckpt0": "sha256:same"}
        system.origins_by_method = {
            config.name: CheckpointBased(
                (config,), TrainingDataUnavailable("training run has no dataset identity")
            )
        }

    assert len(method_major_schedule((first, second))) == 1

    other_run = at_b.model_copy(update={"resolved_run_id": "run-two"})
    second.resolved.specs = [other_run]
    second.origins_by_method = {
        other_run.name: CheckpointBased(
            (other_run,), TrainingDataUnavailable("training run has no dataset identity")
        )
    }
    with pytest.raises(ValueError, match="different data origins"):
        method_major_schedule((first, second))


def test_method_schedule_rejects_mixed_matrix_and_solver_semantics() -> None:
    first = _system("ds", 0, "r0")
    second = _system("ds", 0, "r1")
    config = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    for system in (first, second):
        system.resolved.specs = [config]
        system.cfg.general.params = SolverParams(
            rtol=1e-6,
            atol=1e-10,
            max_iterations=20,
            stopping_criterion="residual_norm",
            m_max=5,
            timing=SINGLE_TIMED_RUN,
        )
        system.cfg.general.data.system_scaling = GershgorinScaling()
        system.cfg.general.data.rhs_scaling = RhsScaling.NONE
    second.cfg.general.data.rhs_scaling = RhsScaling.UNIT

    with pytest.raises(ValueError):
        method_major_schedule((first, second))


def test_method_schedule_rejects_different_method_membership_on_siblings() -> None:
    first = _system("ds", 0, "r0")
    second = _system("ds", 0, "r1")
    identity = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    jacobi = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    first.resolved.specs = [identity, jacobi]
    second.resolved.specs = [identity]

    with pytest.raises(ValueError):
        method_major_schedule((first, second))


def test_matrix_workloads_are_loaded_lazily_per_method_matrix() -> None:
    assert isgeneratorfunction(comparison_schedule.load_matrix_workloads)


def test_matrix_loader_releases_prepared_system_before_next_matrix_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The producer helper must not retain its prior prepared system at ``next()``."""
    first = _system("ds", 0, "r0")
    second = _system("ds", 1, "r1")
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
        system.resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]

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


@dataclass(slots=True)
class _EventMethodRun(RecordedMethodRun):
    """A recorded method run that also logs its facts and persistence into the event list."""

    events: list[str] = field(default_factory=list)

    def record_configured_facts(self, prepared: PreparedMethodPresentation) -> None:
        self.events.append(f"facts:{prepared.method_id}")
        RecordedMethodRun.record_configured_facts(self, prepared)

    def record_method(
        self, workload: MethodWorkload, summary: MethodWorkloadSummary, *, root: Path | None = None
    ) -> None:
        self.events.append("persist")
        RecordedMethodRun.record_method(self, workload, summary, root=root)


@dataclass(slots=True)
class _EventSession(RecordedSession):
    """A recorded session whose method runs log entering and leaving into the event list."""

    events: list[str] = field(default_factory=list)
    method_failures: RecordedFailures = field(default_factory=RecordedFailures)

    @contextmanager
    def method_run(self, run: NamedRun, tags: Mapping[str, str]) -> Generator[_EventMethodRun]:
        method = _EventMethodRun(run, dict(tags), failures=self.method_failures, events=self.events)
        self.methods.append(method)
        self.events.append("child:enter")
        try:
            yield method
        finally:
            self.events.append("child:exit")


class _FailingFailures(RecordedFailures):
    """Failures that are recorded, then fail to persist."""

    def record(self, context: WorkflowFailureContext, exc: Exception) -> None:
        RecordedFailures.record(self, context, exc)
        raise RuntimeError("diagnostics unavailable")


@pytest.fixture
def session(events: list[str]) -> _EventSession:
    return _EventSession(run=MagicMock(), tags={}, events=events)


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch, prepared_method: PreparedMethodFactory) -> list[str]:
    recorded: list[str] = []
    monkeypatch.setattr(comparison_batch, "warm_up_device", lambda device: recorded.append("warm"))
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
        return CompletedMethodWorkload(
            method=name,
            planned=(),
            setup_events=(),
            solve_attempts=(),
            diagnostics=(),
            offline_cost=NO_OFFLINE_COST,
            workload_peak_memory=MeasuredPeakMemory(0),
            config_digest="sha256:" + "0" * 64,
            method_config={"name": str(name)},
            data_evidence=NoFitDataEvidence(),
            presentation=ExecutedMethod(prepared_method(str(name)), ()),
        )

    monkeypatch.setattr(comparison_execute, "execute_method_workload", execute)
    return recorded


def test_device_is_warmed_once_and_each_method_releases_before_the_next(
    events: list[str],
    session: _EventSession,
    training_runs: MlflowClient,
) -> None:
    identity = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    jacobi = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    pending = [
        _system("a", 0, "a-0-0"),
        _system("a", 0, "a-0-1"),
        _system("a", 1, "a-1-0"),
        _system("b", 0, "b-0-0"),
    ]
    for system in pending:
        system.resolved.specs = [identity, jacobi]

    comparison_batch.warm_up_device(torch.device("cpu"))
    workloads = execute_all(
        _batch(pending),
        session=session,
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
    )

    assert [event for event in events if not event.startswith(("child:", "facts:", "persist"))] == [
        "warm",
        "method:identity",
        "matrix:identity:0",
        "matrix:identity:1",
        "matrix:identity:0",
        "release:identity",
        "method:jacobi",
        "matrix:jacobi:0",
        "matrix:jacobi:1",
        "matrix:jacobi:0",
        "release:jacobi",
    ]
    assert len(workloads) == 2


@pytest.mark.parametrize("fits_pod", [True, False], ids=["pod-fit", "no-pod-fit"])
def test_an_unavailable_cuda_fit_device_blocks_only_a_batch_that_fits_a_pod_basis(
    monkeypatch: pytest.MonkeyPatch, fits_pod: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    system = _system("a", 0)
    system.cfg.general.params = replace(system.cfg.general.params, fit_device=FitDeviceSetting.CUDA)
    system.resolved.specs = [
        AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=Path("pod"), rank=2))
        if fits_pod
        else StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    ]

    if fits_pod:
        with pytest.raises(FitDeviceUnavailable) as refused:
            batch_fit_device(_batch([system]), solver_device=CPU)
        assert refused.value.requested is FitDeviceSetting.CUDA
    else:
        assert batch_fit_device(_batch([system]), solver_device=CPU) == CPU


def test_method_child_wraps_execution_and_persistence(
    events: list[str], session: _EventSession, training_runs: MlflowClient
) -> None:
    pending = [_system("a", 0, "a-0-0")]
    pending[0].resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]

    execute_all(
        _batch(pending),
        session=session,
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
    )

    assert session.method_failures.recorded == []
    assert session.failures.recorded == []
    assert events.index("child:enter") < events.index("method:identity")
    assert events.index("method:identity") < events.index("persist")
    assert events.index("persist") < events.index("child:exit")


def test_method_failure_reraises_original_when_failure_sink_also_fails(
    events: list[str], monkeypatch: pytest.MonkeyPatch, training_runs: MlflowClient
) -> None:
    session = _EventSession(
        run=MagicMock(), tags={}, events=events, method_failures=_FailingFailures()
    )
    pending = [_system("a", 0, "a-0-0")]
    pending[0].resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]
    original = RuntimeError("method exploded")
    monkeypatch.setattr(
        comparison_execute, "execute_method_workload", MagicMock(side_effect=original)
    )
    with pytest.raises(RuntimeError) as raised:
        execute_all(
            _batch(pending),
            session=session,
            training_runs=training_runs,
            device=CPU,
            fit_device=CPU,
        )

    assert raised.value is original
    assert "persist" not in events
    [(context, exc)] = session.method_failures.recorded
    assert exc is original
    assert isinstance(context, ComparisonMethodFailureContext)
    assert context.method == "identity"
    assert context.phase.value == "execution"


def test_matrix_loading_failure_records_exact_matrix_context_once_in_child(
    monkeypatch: pytest.MonkeyPatch,
    training_runs: MlflowClient,
) -> None:
    pending = [_system("dataset-a", 7, "system-7")]
    pending[0].resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]
    original = RuntimeError("matrix input broke")
    monkeypatch.setattr(
        comparison_schedule,
        "_load_one_matrix_workload",
        MagicMock(side_effect=original),
    )
    monkeypatch.setattr(comparison_execute, "release_device_memory", lambda: None)

    def consume_bundles(
        method: ResolvedMethod, bundles: Iterable[MatrixWorkload], **kwargs: object
    ) -> CompletedMethodWorkload:
        del method, kwargs
        tuple(bundles)
        raise AssertionError("the matrix load should fail first")

    monkeypatch.setattr(comparison_execute, "execute_method_workload", consume_bundles)
    session = RecordedSession(run=MagicMock(), tags={})

    with pytest.raises(RuntimeError) as raised:
        execute_all(
            _batch(pending),
            session=session,
            training_runs=training_runs,
            device=CPU,
            fit_device=CPU,
        )

    assert raised.value is original
    [method_run] = session.methods
    assert method_run.workloads == []
    assert method_run.failures.recorded == [
        (
            ComparisonMatrixFailureContext(
                phase=ComparisonMatrixPhase.INPUT_LOADING,
                method=PreconditionerName("identity"),
                dataset=DatasetId("dataset-a"),
                matrix_id=MatrixId(7),
            ),
            original,
        )
    ]
    assert session.failures.recorded == []


def test_every_entry_of_a_sweep_shares_the_one_lease_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leases_seen: list[object] = []

    def resolve(cfg: object, context: object, artifact_leases: object) -> None:
        leases_seen.append(artifact_leases)
        raise ValueError("stop after resolution")

    monkeypatch.setattr(comparison_prepare, "validate_comparison_sources", lambda cfg: None)
    monkeypatch.setattr(comparison_prepare, "resolve_comparison_specs", resolve)
    monkeypatch.setattr(comparison_prepare, "_undescribed_failure", lambda entry, exc: exc)
    shared_leases = MagicMock()
    context = ComparisonResolutionContext(
        topology=MagicMock(),
        case_config_path=MagicMock(),
        settings=MagicMock(),
        load_dataset=NO_DATASET_READS,
        tracking=MagicMock(),
        artifact_leases=shared_leases,
    )

    for _ in range(3):
        prepare_comparison_entry(MagicMock(), MagicMock(), context)

    assert leases_seen == [shared_leases] * 3
    shared_leases.__exit__.assert_not_called()


def test_method_run_forwards_the_cohort_presentation_of_its_own_method(
    session: _EventSession,
    monkeypatch: pytest.MonkeyPatch,
    dataset_presentation: DatasetPresentation,
    training_runs: MlflowClient,
) -> None:
    cohort = prepare_presentations(
        UnvalidatedComparisonPresentation(
            methods=tuple(
                MethodPresentationCandidate(
                    PreconditionerName(name),
                    StandaloneMethodPresentation(ScientificDescription(base)),
                )
                for name, base in (("identity", "Identity"), ("jacobi", "Jacobi"))
            ),
            scope=ComparisonScopePresentation(dataset_presentation),
        )
    )
    system = _system("a", 0, "a-0-0")
    system.resolved.specs = [
        StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
        StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
    ]
    system.__dict__["presentation"] = cohort
    forwarded: dict[str, PreparedMethodPresentation] = {}

    def execute(
        method: ResolvedMethod,
        bundles: object,
        *,
        prepared: PreparedMethodPresentation,
        **_: object,
    ) -> CompletedMethodWorkload:
        del bundles
        forwarded[str(method.name)] = prepared
        return CompletedMethodWorkload(
            method=method.name,
            planned=(),
            setup_events=(),
            solve_attempts=(),
            diagnostics=(),
            offline_cost=NO_OFFLINE_COST,
            workload_peak_memory=MeasuredPeakMemory(0),
            config_digest="sha256:" + "0" * 64,
            method_config={"name": str(method.name)},
            data_evidence=NoFitDataEvidence(),
            presentation=ExecutedMethod(prepared, ()),
        )

    monkeypatch.setattr(comparison_execute, "execute_method_workload", execute)

    execute_all(
        _batch([system]),
        session=session,
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
    )

    assert forwarded == {
        "identity": cohort.method(PreconditionerName("identity")),
        "jacobi": cohort.method(PreconditionerName("jacobi")),
    }


def test_method_child_is_named_by_its_presentation_and_logs_configured_facts_before_executing(
    events: list[str], session: _EventSession, training_runs: MlflowClient
) -> None:
    pending = [_system("a", 0, "a-0-0")]
    pending[0].resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]

    execute_all(
        _batch(pending),
        session=session,
        training_runs=training_runs,
        device=CPU,
        fit_device=CPU,
    )

    [method_run] = session.methods
    assert run_name_text(method_run.run) == "Jacobi"
    assert method_run.tags["method_id"] == "identity"
    assert method_run.tags["method_label"] == "Jacobi"
    assert events.index("child:enter") < events.index("facts:identity")
    assert events.index("facts:identity") < events.index("method:identity")
