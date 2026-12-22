"""Checkpoints are loaded once per method workload, before timed builds, and borrowed by builds."""

from __future__ import annotations

import gc
from pathlib import Path
from types import MappingProxyType

import pytest
import torch

from neuralls.composition.comparison._method_fit import NoMethodFit
from neuralls.composition.comparison._preconditioner_setup import (
    PreconditionerService,
)
from neuralls.composition.comparison.comparison_run import execute_method_workload
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    MatrixWorkload,
    ResolvedMethod,
)
from neuralls.composition.preconditioners.checkpoint_store import (
    CheckpointLoaders,
    CheckpointStore,
    PredictorKey,
)
from neuralls.composition.preconditioners.factory import create_preconditioner
from neuralls.composition.preconditioners.preloading import preload_checkpoints
from neuralls.composition.preconditioners.trained_checkpoints import (
    NO_TRAINED_CHECKPOINTS,
    TrainedCheckpoints,
    UnresolvedCheckpointError,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.config import SolverParams
from neuralls.platform.config.models.preconditioner import (
    NeuralAMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    NeuralTransferConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.dlkit.predictor_adapter import OwningDLKitNeuralPreconditioner
from neuralls.shared.timing import TimingRepeatPolicy
from neuralls.shared.types import AssignmentId, DatasetId
from tests.composition.workload_support import matrix_bundle
from tests.fakes.predictor import RecordingAdapter
from tests.loaders_support import CPU, cpu_loaders
from tests.presentation_support import PreparedMethodFactory

CHECKPOINT_DIR = Path("virtual/checkpoints")
NET, PROLONGATION, RESTRICTION = AssignmentId("net"), AssignmentId("p"), AssignmentId("r")
TRAINED = TrainedCheckpoints(
    MappingProxyType(
        {
            NET: Path("model.ckpt"),
            PROLONGATION: CHECKPOINT_DIR / "p.ckpt",
            RESTRICTION: CHECKPOINT_DIR / "r.ckpt",
        }
    )
)
"""Where each assignment's trained model lies."""


@pytest.fixture
def adapter() -> RecordingAdapter:
    return RecordingAdapter()


@pytest.fixture
def loaders(adapter: RecordingAdapter) -> CheckpointLoaders:
    return cpu_loaders(adapter)


@pytest.fixture
def matrix() -> torch.Tensor:
    return torch.eye(3, dtype=torch.float64)


@pytest.fixture
def checkpoint() -> Path:
    return TRAINED.paths[NET]


def test_store_loads_each_key_once_and_releases_each_predictor_once(checkpoint: Path) -> None:
    store = CheckpointStore()
    adapter = RecordingAdapter()
    key = PredictorKey(checkpoint)

    first = store.load_predictor(key, lambda: adapter.create_predictor(checkpoint))
    second = store.load_predictor(key, lambda: adapter.create_predictor(checkpoint))
    store.release()

    assert first is second
    assert len(adapter.created) == 1
    assert adapter.created[0].cleanups == 1
    assert store.predictor(key) is None


def test_a_built_preconditioner_gc_does_not_unload_the_shared_predictor(
    checkpoint: Path, matrix: torch.Tensor
) -> None:
    """A discarded timing repeat must not unload the predictor the kept build still uses."""
    store = CheckpointStore()
    adapter = RecordingAdapter()
    cfg = NeuralPreconditionerConfig(assignment=NET)
    preload_checkpoints(cfg, matrix, store, cpu_loaders(adapter), TRAINED)

    discarded = create_preconditioner(matrix, cfg, preloaded=store, trained=TRAINED)
    kept = create_preconditioner(matrix, cfg, preloaded=store, trained=TRAINED)
    del discarded
    gc.collect()

    assert len(adapter.created) == 1
    assert adapter.created[0].cleanups == 0
    del kept
    gc.collect()
    store.release()
    assert adapter.created[0].cleanups == 1


def test_without_a_preload_the_built_preconditioner_owns_and_releases_its_predictor(
    checkpoint: Path, matrix: torch.Tensor
) -> None:
    adapter = RecordingAdapter()
    cfg = NeuralPreconditionerConfig(assignment=NET)

    precond = create_preconditioner(matrix, cfg, loaders=cpu_loaders(adapter), trained=TRAINED)
    assert isinstance(precond, OwningDLKitNeuralPreconditioner)
    precond.cleanup()
    precond.cleanup()

    assert len(adapter.created) == 1
    assert adapter.created[0].cleanups == 2  # the predictor's own cleanup is idempotent


def test_preload_covers_every_checkpoint_of_a_neural_amg(
    matrix: torch.Tensor, adapter: RecordingAdapter, loaders: CheckpointLoaders
) -> None:
    cfg = NeuralAMGPreconditionerConfig(
        prolongation=NeuralTransferConfig(assignment=PROLONGATION),
        restriction=NeuralTransferConfig(assignment=RESTRICTION),
    )
    store = CheckpointStore()

    preload_checkpoints(cfg, matrix, store, loaders, TRAINED)
    preload_checkpoints(cfg, matrix, store, loaders, TRAINED)

    assert sorted(p.path.name for p in adapter.created) == ["p.ckpt", "r.ckpt"]


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every preload and build the method workload's service performs, in order."""
    recorded: list[str] = []
    real_create = PreconditionerService.create_preconditioner

    def preload(self: PreconditionerService, matrix: torch.Tensor, config: object) -> None:
        recorded.append("preload")

    def create(
        self: PreconditionerService, matrix: torch.Tensor, config: StandardPreconditionerConfig
    ):
        recorded.append("build")
        return real_create(self, matrix, config)

    monkeypatch.setattr(PreconditionerService, "preload", preload)
    monkeypatch.setattr(PreconditionerService, "create_preconditioner", create)
    return recorded


@pytest.fixture
def jacobi() -> ResolvedMethod:
    return ResolvedMethod(StandardPreconditionerConfig(type=PreconditionerType.JACOBI))


def _solver_params(repeats: int) -> SolverParams:
    return SolverParams(
        rtol=1e-6,
        atol=1e-10,
        max_iterations=50,
        stopping_criterion="residual_norm",
        m_max=10,
        timing=TimingRepeatPolicy(repeats=repeats, warmup=0),
    )


def _run(
    method: ResolvedMethod,
    bundles: tuple[MatrixWorkload, ...],
    *,
    repeats: int,
    settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    datasets: dict[DatasetId, DatasetPresentation],
) -> CompletedMethodWorkload:
    return execute_method_workload(
        method,
        bundles,
        prepared=prepared_method(str(method.name)),
        origin=NoFitData(),
        datasets=datasets,
        params=_solver_params(repeats),
        settings=settings,
        device=CPU,
        fit=NoMethodFit(),
    )


def test_preload_runs_once_per_matrix_before_all_its_timed_builds(
    events: list[str],
    jacobi: ResolvedMethod,
    neuralls_settings: NeurallsSettings,
    prepared_method: PreparedMethodFactory,
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> None:
    _run(
        jacobi,
        (matrix_bundle(1), matrix_bundle(2)),
        repeats=3,
        settings=neuralls_settings,
        prepared_method=prepared_method,
        datasets=group_datasets,
    )

    # Each matrix's repeats are timed twice: warm memos first (3 repeats plus its forced warm-up),
    # then fresh memos (3 repeats).
    assert events == ["preload", *["build"] * 7, "preload", *["build"] * 7]


@pytest.fixture
def neural() -> NeuralPreconditionerConfig:
    return NeuralPreconditionerConfig(type=PreconditionerType.NEURAL, assignment=NET)


def test_a_ref_whose_trained_model_was_not_resolved_is_rejected_naming_its_assignment(
    matrix: torch.Tensor, neural: NeuralPreconditionerConfig, loaders: CheckpointLoaders
) -> None:
    with CheckpointStore() as store, pytest.raises(UnresolvedCheckpointError) as unresolved:
        preload_checkpoints(neural, matrix, store, loaders, NO_TRAINED_CHECKPOINTS)

    assert unresolved.value.assignment == NET
