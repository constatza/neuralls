"""Tests for neuralls.composition.assignments.comparison_batch."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tomli_w
import torch
from mlflow.tracking import MlflowClient

from neuralls.composition.assignments import comparison_batch, comparison_prepare
from neuralls.composition.assignments.comparison_batch import (
    run_comparison_batch,
)
from neuralls.composition.assignments.comparison_prepare import (
    prepare_comparison_entry,
)
from neuralls.composition.assignments.comparison_prepared import (
    PendingComparison,
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
    ResolvedComparisonSpecs,
)
from neuralls.composition.assignments.comparison_topology import (
    resolve_comparison_topology,
)
from neuralls.composition.comparison._input_resolution import resolve_comparison_input
from neuralls.composition.comparison._offline_cost import resolve_offline_cost
from neuralls.composition.comparison.comparison_run import execute_method_workload
from neuralls.composition.comparison.config_assembler import bind_comparison_config
from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    NoFitData,
    TrainingDataUnavailable,
)
from neuralls.composition.comparison.models import (
    ComparisonCompleted,
    ComparisonEntryFailed,
    ComparisonParams,
    CompletedMethodWorkload,
    MatrixWorkload,
    PlannedSystem,
    ResolvedComparisonInput,
    ResolvedMethod,
)
from neuralls.domain.identity import IdentityTag, Reused, StageIdentity
from neuralls.domain.presentation.methods import PreparedMethodPresentation
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.config import ComparisonData, ComparisonGeneral, SolverParams
from neuralls.domain.solver.models.cost import Known, NotApplicable, Unavailable
from neuralls.domain.solver.models.provenance import (
    HeldOutMatrix,
    MatrixProvenance,
)
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.models.checkpoint_refs import (
    ByAlias,
    RegisteredModelRefConfig,
)
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    ComparisonRegistryEntry,
)
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.digest import canonical_digest
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import (
    ComparisonRhsSourceKind,
    CostProvenance,
    DatasetId,
    MatrixId,
    RowKind,
)
from tests.comparison_support import (
    mock_cfg,
    planned_system,
    write_dataset_config,
    write_experiments_config,
)
from tests.environment_support import SESSION_ENVIRONMENT
from tests.fakes.comparison_runs import RecordingTrackingServices
from tests.fakes.split_store import InMemorySplitStore
from tests.presentation_support import NO_DATASET_READS
from tests.solver_support import SINGLE_TIMED_RUN

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")


_RESOLVE_COMPARISON_CONFIG = (
    "neuralls.composition.comparison.config_assembler.resolve_comparison_config"
)
_RESOLVE_MODELS = "neuralls.composition.assignments.comparison_resolution.resolve_preconditioner_models_with_warnings"
NO_RUNNABLE_PRECONDITIONERS = "No runnable preconditioners remain after model resolution."


def _write_comparison_config(path: Path) -> None:
    matrix_path = path.parent / "matrix.npy"
    rhs_path = path.parent / "rhs.npy"
    path.write_text(
        "\n".join(
            [
                "[general]",
                "",
                "[general.params]",
                "rtol = 1.0e-6",
                "atol = 1.0e-14",
                "max_iterations = 10",
                'stopping_criterion = "residual_norm"',
                "m_max = 20",
                "",
                "[general.data]",
                f'matrix_path = "{matrix_path.as_posix()}"',
                f'rhs_path = "{rhs_path.as_posix()}"',
                "",
                "[[preconditioners]]",
                'name = "identity"',
                'type = "identity"',
            ]
        ),
        encoding="utf-8",
    )


def _solver_params(tmp_path: Path) -> ComparisonGeneral:
    return ComparisonGeneral(
        params=SolverParams(
            rtol=1.0e-6,
            atol=1.0e-14,
            max_iterations=10,
            stopping_criterion="residual_norm",
            m_max=20,
            timing=SINGLE_TIMED_RUN,
        ),
        data=ComparisonData(
            matrix_path=tmp_path / "matrix.npy",
            rhs_path=tmp_path / "rhs.npy",
        ),
    )


def _write_system_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal matrix/RHS arrays used by comparison preflight."""
    matrix_path = tmp_path / "matrix.npy"
    rhs_path = tmp_path / "rhs.npy"
    np.save(matrix_path, np.eye(2, dtype=np.float64))
    np.save(rhs_path, np.array([[1.0, 0.0]], dtype=np.float64))
    return matrix_path, rhs_path


def _registered_ref(name: str, alias: str) -> RegisteredModelRefConfig:
    return RegisteredModelRefConfig(name=name, selector=ByAlias(alias=alias))


@pytest.fixture(autouse=True)
def _scope(stub_matrix_scope: object) -> None:
    """These tests mock the case registry, so the matrix dataset's presentation is supplied."""


@pytest.fixture(autouse=True)
def stub_comparison_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests drive the workflow with mocked configs; identity derivation has its own tests."""
    monkeypatch.setattr(
        "neuralls.composition.assignments.comparison_prepare.comparison_identity",
        lambda *_args, **_kwargs: StageIdentity.build(
            "comparison", {"stub": canonical_digest("stub")}
        ),
    )


def _make_entry(comparison_id: str = "test") -> ComparisonRegistryEntry:
    """Build a minimal ComparisonRegistryEntry for direct preparation calls."""
    return ComparisonRegistryEntry(
        id=comparison_id,
        matrix_dataset="solutions",
        rhs_source={"kind": "gaussian"},
    )


def _build_split_pinned_dataset(root: Path) -> Path:
    """Single-matrix, 3-row dataset with a pinned split test fold of rows (1, 2)."""
    from dlkit.infrastructure.io.index import save_split_indices
    from dlkit.infrastructure.types.split import IndexSplit

    from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
    from tests.dataset_support import build_test_dataset

    root.mkdir(parents=True, exist_ok=True)
    matrix = np.array([[4.0, -1.0], [-1.0, 3.0]], dtype=np.float64)
    matrix_path = root / "matrix.npy"
    np.save(matrix_path, matrix)
    dataset_dir = root / "dataset"
    build_test_dataset(
        SourceSpec(matrix_path=str(matrix_path)),
        DatasetSpec(
            mixture=MixtureSpec(counts={"neutral_ones": 3}, seed=42, shuffle=False),
            scaling=NoScaling(),
        ),
        str(dataset_dir),
        dataset_format="hdf5",
    )
    save_split_indices(
        IndexSplit(train=(0,), validation=(), test=(1, 2), predict=None),
        dataset_dir / "split.json",
    )
    return dataset_dir


def _executing(pending: PendingComparison) -> PreparedComparisonExecution:
    """Narrow a pending comparison to the execution the test expects it to be."""
    match pending:
        case PreparedComparisonExecution():
            return pending
        case _:
            pytest.fail(f"expected a prepared execution, got {pending!r}")


def _resolved_input_of(prepared: PreparedComparisonExecution) -> ResolvedComparisonInput:
    """Resolve the input a prepared system will solve, from its own config and planned binding."""
    data = prepared.cfg.general.data
    return resolve_comparison_input(
        matrix_provenance=prepared.planned.provenance,
        matrix_path=Path(data.matrix_path),
        matrix_dataset_id=prepared.entry.matrix_dataset,
        matrix_index=data.matrix_index,
        require_non_residual_rhs=data.require_non_residual_rhs,
        seed=data.selection_seed,
        rhs_source_kind=data.rhs_source_kind,
        rhs_source_params=data.rhs_source_params,
    )


@pytest.fixture
def experiments_config(tmp_path: Path) -> Path:
    """A case config whose comparison baseline is a lone identity preconditioner."""
    path = tmp_path / "experiments.toml"
    write_experiments_config(path)
    return path


@pytest.fixture
def system_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Minimal matrix and RHS arrays on disk, as the input-source preflight reads them."""
    return _write_system_inputs(tmp_path)


@pytest.fixture
def identity_cfg(system_inputs: tuple[Path, Path]) -> MagicMock:
    """A mocked comparison config over `system_inputs` with the identity preconditioner."""
    matrix_path, rhs_path = system_inputs
    return mock_cfg(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )


@pytest.fixture
def split_pinned_dataset(tmp_path: Path) -> Path:
    """A single-matrix, 3-row dataset with a pinned split test fold of rows (1, 2)."""
    return _build_split_pinned_dataset(tmp_path)


@pytest.fixture
def prepare_entry(
    experiments_config: Path, neuralls_settings: NeurallsSettings
) -> Iterator[Callable[[ComparisonConfig, PlannedSystem], PendingComparison]]:
    """Prepare one entry through `prepare_comparison_entry`, releasing its leases afterwards.

    Per-system reuse is off, so preparation never queries MLflow.
    """
    with contextlib.ExitStack() as stack:

        def prepare(cfg: ComparisonConfig, planned: PlannedSystem) -> PendingComparison:
            context = ComparisonResolutionContext(
                topology=resolve_comparison_topology(
                    CaseConfigPath(experiments_config),
                    neuralls_settings,
                ),
                case_config_path=experiments_config,
                settings=neuralls_settings,
                load_dataset=NO_DATASET_READS,
                tracking=MagicMock(),
            )
            pending = prepare_comparison_entry(cfg, planned, context)
            if isinstance(pending, PreparedComparisonExecution):
                stack.enter_context(pending.cleanup)
            return pending

        yield prepare


@pytest.fixture
def legacy_hit_context(
    experiments_config: Path, neuralls_settings: NeurallsSettings
) -> tuple[ComparisonResolutionContext, MagicMock]:
    """A legacy identity store claiming a per-system comparison hit."""
    tracking = MagicMock()
    tracking.identity_store.return_value.find.return_value = Reused(run_id="legacy-comparison")
    context = ComparisonResolutionContext(
        topology=resolve_comparison_topology(
            CaseConfigPath(experiments_config),
            neuralls_settings,
        ),
        case_config_path=experiments_config,
        settings=neuralls_settings,
        load_dataset=NO_DATASET_READS,
        tracking=tracking,
    )
    return context, tracking


def test_legacy_per_system_identity_hit_cannot_skip_method_provenance_gate(
    identity_cfg: MagicMock,
    legacy_hit_context: tuple[ComparisonResolutionContext, MagicMock],
) -> None:
    context, tracking = legacy_hit_context
    prepared = prepare_comparison_entry(identity_cfg, planned_system(_make_entry()), context)
    try:
        assert isinstance(prepared, PreparedComparisonExecution)
        tracking.identity_store.assert_not_called()
    finally:
        if isinstance(prepared, PreparedComparisonExecution):
            prepared.cleanup.close()


def test_prepare_injects_master_topology(
    experiments_config: Path,
    identity_cfg: MagicMock,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    prepared = _executing(prepare_entry(identity_cfg, planned_system(_make_entry())))

    assert prepared.topology.experiment_name == CaseConfigPath(experiments_config).experiment_name


def test_prepare_keeps_the_entry_indices_unchanged(
    system_inputs: tuple[Path, Path],
    identity_cfg: MagicMock,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    """Case-driven comparison forwards the entry's explicit sample indices unchanged."""
    _, rhs_path = system_inputs
    identity_cfg.general.data.matrix_index = 4
    identity_cfg.general.data.rhs_source_params["sample_index"] = 9
    np.save(rhs_path, np.eye(10, 2, dtype=np.float64))

    prepared = _executing(prepare_entry(identity_cfg, planned_system(_make_entry())))

    data = prepared.cfg.general.data
    assert data.matrix_index == 4
    assert data.rhs_source_params == {
        "path": rhs_path,
        "sample_index": 9,
        "row_kind": RowKind.STANDARD,
        "scale": 1.0,
    }


def test_prepare_binds_the_planned_dataset_row_and_planner_provenance(
    split_pinned_dataset: Path,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    """A dataset-kind system solves on its planned held-out row, with the planner's provenance."""
    cfg = mock_cfg(
        matrix_path=split_pinned_dataset,
        rhs_path=None,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )
    cfg.general.data.rhs_source_kind = ComparisonRhsSourceKind.DATASET
    cfg.general.data.rhs_source_params = {"sample_index": 1}
    planned = replace(
        planned_system(_make_entry(), rhs_row=1),
        provenance=HeldOutMatrix(matrix_id=MatrixId(9), raw_matrix_index=0),
    )

    prepared = _executing(prepare_entry(cfg, planned))

    resolved_input = _resolved_input_of(prepared)
    assert resolved_input.rhs_sample_index == 1
    assert resolved_input.matrix_provenance == HeldOutMatrix(
        matrix_id=MatrixId(9), raw_matrix_index=0
    )


def test_prepare_generated_rhs_accepts_matrix_only_input(
    system_inputs: tuple[Path, Path],
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    """Generated-RHS comparisons should prevalidate only the matrix source."""
    matrix_path, _ = system_inputs
    cfg = mock_cfg(
        matrix_path=matrix_path,
        rhs_path=None,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )
    cfg.general.data.rhs_source_kind = ComparisonRhsSourceKind.GAUSSIAN
    cfg.general.data.rhs_source_params = {"mean": 0.0, "std": 1.0}
    cfg.general.data.selection_seed = 5

    prepared = _executing(prepare_entry(cfg, planned_system(_make_entry())))

    assert prepared.cfg.general.data.rhs_path is None


@pytest.fixture
def case_with_absent_reference() -> CaseConfig:
    """A case whose configured reference names no method it compares."""
    return CaseConfig.model_validate(
        {
            "comparison_baseline": {
                "reference_preconditioner": "amg",
                "preconditioners": [{"name": "identity", "type": "identity"}],
            }
        }
    )


def test_a_reference_outside_the_methods_does_not_stop_preparation(
    system_inputs: tuple[Path, Path],
    case_with_absent_reference: CaseConfig,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    """Compare reads no reference; the report resolves it (``ReferenceUnavailable`` there)."""
    matrix_path, _ = system_inputs
    planned = planned_system(_make_entry())
    cfg = bind_comparison_config(
        case_with_absent_reference.compare,
        case_with_absent_reference.presentation.notation_policy(),
        planned,
        matrix_path=matrix_path,
    )

    prepared = _executing(prepare_entry(cfg, planned))

    assert [spec.name for spec in prepared.resolved.specs] == ["identity"]


def test_prepare_does_not_require_split_artifacts(
    identity_cfg: MagicMock,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    """Case-driven comparison should not inspect DLKit split artifacts."""
    with patch(
        "neuralls.platform.tracking.splits.download_split_indices",
        autospec=True,
        side_effect=AssertionError("split artifacts should not be consulted"),
    ):
        pending = prepare_entry(identity_cfg, planned_system(_make_entry()))

    assert isinstance(pending, PreparedComparisonExecution)


@pytest.fixture
def unavailable_training_config(tmp_path: Path) -> Path:
    """A training data config that does not exist; an invalid one raises instead."""
    return tmp_path / "training-data.toml"


def test_preparation_keeps_checkpoint_when_training_data_config_is_unavailable(
    unavailable_training_config: Path,
    system_inputs: tuple[Path, Path],
    experiments_config: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    matrix_path, rhs_path = system_inputs
    method = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        architecture="Test network",
        checkpoint_path=Path("model.ckpt"),
        resolved_run_id="training-run",
        data_source=DatasetFile(unavailable_training_config),
    )
    cfg = mock_cfg(matrix_path=matrix_path, rhs_path=rhs_path, preconditioners=[method])
    tracking = MagicMock()
    run = MagicMock()
    run.data.tags = {IdentityTag.COMPONENTS: json.dumps({"dataset": "sha256:" + "a" * 16})}
    run.info.start_time = 1000
    run.info.end_time = 4000
    tracking.client.return_value.get_run.return_value = run
    context = ComparisonResolutionContext(
        topology=resolve_comparison_topology(
            CaseConfigPath(experiments_config),
            neuralls_settings,
        ),
        case_config_path=experiments_config,
        settings=neuralls_settings,
        load_dataset=NO_DATASET_READS,
        tracking=tracking,
    )
    with patch.object(
        comparison_prepare,
        "resolve_comparison_specs",
        return_value=ResolvedComparisonSpecs(specs=[method], warnings=(), checkpoint_digests={}),
    ):
        prepared = _executing(prepare_comparison_entry(cfg, planned_system(_make_entry()), context))
        sibling = _executing(prepare_comparison_entry(cfg, planned_system(_make_entry()), context))
    try:
        origin = prepared.origins_by_method[method.name]
        assert isinstance(origin, CheckpointBased)
        assert origin.training_data == TrainingDataUnavailable(
            "training dataset config is unavailable"
        )
        offline = resolve_offline_cost(
            origin,
            runs=tracking.client.return_value,
            splits=InMemorySplitStore(),
            measured_fit=NotApplicable(),
            run_costs=prepared.training_run_costs,
        )
        assert offline.generation == Unavailable("training dataset config is unavailable")
        assert offline.fit == Known(3.0, None, CostProvenance.HISTORICAL)
        tracking.client.return_value.get_run.assert_called_once_with("training-run")
    finally:
        prepared.cleanup.close()
        sibling.cleanup.close()


def test_prepare_warns_and_continues_when_neural_resolution_fails(
    system_inputs: tuple[Path, Path],
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    matrix_path, rhs_path = system_inputs
    cfg = mock_cfg(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        preconditioners=[
            StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
            NeuralPreconditionerConfig(
                type=PreconditionerType.NEURAL,
                model_ref=_registered_ref("MissingFFNN", "solutions"),
            ),
        ],
    )
    skipped = (
        "Skipping neural preconditioner 'missing-neural': Registered model 'MissingFFNN' not found",
    )

    with patch(
        _RESOLVE_MODELS,
        return_value=MagicMock(
            specs=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
            warnings=skipped,
        ),
    ):
        prepared = _executing(prepare_entry(cfg, planned_system(_make_entry())))

    assert prepared.resolved.warnings == skipped
    assert [spec.name for spec in prepared.resolved.specs] == ["identity"]


def test_prepare_fails_if_all_preconditioners_are_skipped(
    system_inputs: tuple[Path, Path],
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    matrix_path, rhs_path = system_inputs
    cfg = mock_cfg(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        preconditioners=[
            NeuralPreconditionerConfig(
                type=PreconditionerType.NEURAL,
                model_ref=_registered_ref("MissingFFNN", "solutions"),
            ),
        ],
    )

    with patch(
        _RESOLVE_MODELS,
        return_value=MagicMock(
            specs=[],
            warnings=(
                "Skipping neural preconditioner 'missing-neural': Registered model 'MissingFFNN' not found",
            ),
        ),
    ):
        pending = prepare_entry(cfg, planned_system(_make_entry()))

    assert isinstance(pending, ComparisonEntryFailed)
    assert pending.reason == NO_RUNNABLE_PRECONDITIONERS


def test_prepare_ignores_unrelated_broken_experiments(
    tmp_path: Path,
    system_inputs: tuple[Path, Path],
    experiments_config: Path,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    (tmp_path / "datasets").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "jobs").mkdir()
    (tmp_path / "datasets" / "valid-dataset.toml").write_text(
        'id = "valid-dataset"\n',
        encoding="utf-8",
    )
    (tmp_path / "models" / "valid-model.toml").write_text(
        "[model]\nname = 'NormScaledLinearFFNN'\nmodule_path = 'dlkit.nn'\n\n[data]\nname = 'FlexibleDataset'\n\n[data.module]\nname = 'ArrayDataModule'",
        encoding="utf-8",
    )
    (tmp_path / "jobs" / "valid-job.toml").write_text(
        '[run]\ntype = "train"\nseed = 42\nmodel = "../models/valid-model.toml"\ndata = "../models/valid-model.toml"\n\n[training.trainer]\nmax_epochs = 1\n\n[training.optimizer.default_optimizer]\nname = "AdamW"\nlr = 1e-3',
        encoding="utf-8",
    )
    experiments_config.write_text(
        """
[[datasets]]
path = "datasets/valid-dataset.toml"

[[jobs]]
id = "valid-job"
path = "jobs/valid-job.toml"

[[assignments]]
id = "valid-exp"
dataset = "valid-dataset"
job = "valid-job"
        """.strip(),
        encoding="utf-8",
    )
    matrix_path, rhs_path = system_inputs
    cfg = mock_cfg(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        preconditioners=[
            NeuralPreconditionerConfig(
                type=PreconditionerType.NEURAL,
                architecture="Linear Net",
                model_ref=_registered_ref("NormScaledLinearFFNN", "residuals-100"),
            ),
        ],
    )

    with patch(
        _RESOLVE_MODELS,
        return_value=MagicMock(specs=cfg.preconditioners, warnings=()),
    ) as mock_resolve_specs:
        pending = prepare_entry(cfg, planned_system(_make_entry()))

    assert isinstance(pending, PreparedComparisonExecution)
    assert mock_resolve_specs.call_args.kwargs["assignment_contexts"] is None


@pytest.mark.parametrize(
    "missing_matrix_name",
    ["missing-matrix.npy", "solutions"],
    ids=["matrix-file", "known-dataset-dir"],
)
def test_prepare_fails_when_the_matrix_input_is_missing(
    tmp_path: Path,
    missing_matrix_name: str,
    system_inputs: tuple[Path, Path],
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PendingComparison],
) -> None:
    _, rhs_path = system_inputs
    cfg = mock_cfg(
        matrix_path=tmp_path / missing_matrix_name,
        rhs_path=rhs_path,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )

    pending = prepare_entry(cfg, planned_system(_make_entry()))

    assert isinstance(pending, ComparisonEntryFailed)
    assert pending.comparison_id == "test"


@pytest.mark.usefixtures("stub_input_gate", "stub_setup_tracking")
def test_comparison_sweep_runs_one_system_per_held_out_matrix_and_rhs_draw(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    sparse_id_dataset: Path,
    pin_test_fold: Callable[[Path, tuple[int, ...]], None],
    fake_tracking: RecordingTrackingServices,
) -> None:
    """A `first_n` sweep over a multi-matrix dataset solves each selected matrix `rhs_count` times.

    Matrix ids (5, 9) differ from every storage row, so the run proves the
    runner loads each matrix by its planned row and tags it with the planner's
    held-out provenance.
    """
    dataset_dir = neuralls_settings.processed_dir / "solutions"
    dataset_dir.parent.mkdir(parents=True)
    sparse_id_dataset.rename(dataset_dir)
    pin_test_fold(dataset_dir, (0, 1, 2, 3))

    experiments_config = tmp_path / "experiments.toml"
    payload: dict[str, object] = {
        "comparison_baseline": {
            "rtol": 1.0e-6,
            "atol": 1.0e-14,
            "max_iterations": 10,
            "stopping_criterion": "residual_norm",
            "m_max": 20,
            "system_scaling": {"kind": "none"},
            "preconditioners": [{"name": "identity", "type": "identity"}],
        },
        "datasets": [{"path": "datasets/solutions.toml"}],
        "comparison_sweeps": [
            {
                "matrix_dataset": "solutions",
                "rhs_source": {"kind": "gaussian"},
                "rhs_count": 2,
                "seed": 42,
                "selector": {"kind": "first_n", "n": 2},
                "id_prefix": "sweep",
            }
        ],
    }
    (tmp_path / "datasets").mkdir(exist_ok=True)
    write_dataset_config(tmp_path / "datasets" / "solutions.toml", "solutions")
    with experiments_config.open("wb") as fh:
        tomli_w.dump(payload, fh)

    inputs: list[ResolvedComparisonInput] = []
    bundles_seen: list[MatrixWorkload] = []

    def capture_resolved_input(
        *,
        matrix_path: Path,
        matrix_dataset_id: str,
        matrix_index: int,
        matrix_provenance: MatrixProvenance,
        require_non_residual_rhs: bool,
        seed: int | None,
        rhs_source_kind: ComparisonRhsSourceKind | str,
        rhs_source_params: dict[str, object] | None,
    ) -> ResolvedComparisonInput:
        resolved = resolve_comparison_input(
            matrix_path=matrix_path,
            matrix_dataset_id=matrix_dataset_id,
            matrix_index=matrix_index,
            matrix_provenance=matrix_provenance,
            require_non_residual_rhs=require_non_residual_rhs,
            seed=seed,
            rhs_source_kind=rhs_source_kind,
            rhs_source_params=rhs_source_params,
        )
        inputs.append(resolved)
        return resolved

    def capture_workload(
        method: ResolvedMethod,
        bundles: Iterable[MatrixWorkload],
        *,
        prepared: PreparedMethodPresentation,
        origin: NoFitData,
        training_run_costs: Mapping[str, Known | Unavailable],
        datasets: Mapping[DatasetId, DatasetPresentation],
        notation: NotationPolicy,
        params: SolverParams,
        settings: NeurallsSettings,
        training_runs: MlflowClient,
        device: torch.device,
        fit_device: torch.device,
    ) -> CompletedMethodWorkload:
        bundle_sequence = tuple(bundles)
        bundles_seen.extend(bundle_sequence)
        return execute_method_workload(
            method,
            bundle_sequence,
            prepared=prepared,
            origin=origin,
            training_run_costs=training_run_costs,
            datasets=datasets,
            notation=notation,
            params=params,
            settings=settings,
            training_runs=training_runs,
            device=device,
            fit_device=device,
        )

    with (
        patch(
            "neuralls.composition.assignments.comparison_schedule.resolve_comparison_input",
            side_effect=capture_resolved_input,
        ),
        patch(
            "neuralls.composition.assignments.comparison_execute.execute_method_workload",
            side_effect=capture_workload,
        ),
    ):
        outcomes = run_comparison_batch(
            CaseConfigPath.resolve(experiments_config),
            ComparisonParams(),
            neuralls_settings,
            tracking=fake_tracking,
        )

    assert all(isinstance(outcome, ComparisonCompleted) and outcome.summary for outcome in outcomes)
    assert [outcome.comparison_id for outcome in outcomes] == [
        "sweep-5-0",
        "sweep-5-1",
        "sweep-9-0",
        "sweep-9-1",
    ]
    expected_provenance = [
        HeldOutMatrix(matrix_id=MatrixId(5), raw_matrix_index=0),
        HeldOutMatrix(matrix_id=MatrixId(5), raw_matrix_index=0),
        HeldOutMatrix(matrix_id=MatrixId(9), raw_matrix_index=2),
        HeldOutMatrix(matrix_id=MatrixId(9), raw_matrix_index=2),
    ]
    assert [i.matrix_provenance for i in inputs] == expected_provenance
    assert [float(i.matrix[0, 0]) for i in inputs] == [5.0, 5.0, 9.0, 9.0]
    # The dataset is unscaled and the case asks for no scaling, so a stored matrix is
    # staged as is: the diagonal 2x2 matrices keep spectral norms 5 and 9.
    assert [
        float(torch.linalg.matrix_norm(bundle.matrix.to_dense(), ord=2)) for bundle in bundles_seen
    ] == pytest.approx([5.0, 9.0])
    # Each system draws its own RHS, so no two vectors coincide.
    assert len({tuple(i.rhs) for i in inputs}) == 4


@pytest.mark.usefixtures("stub_input_gate", "stub_setup_tracking")
def test_an_external_rhs_of_the_wrong_length_fails_only_its_own_system(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    single_matrix_dataset: Path,
    pin_test_fold: Callable[[Path, tuple[int, ...]], None],
    fake_tracking: RecordingTrackingServices,
) -> None:
    """A raw RHS that does not fit the native 2x2 matrix fails its system; the batch goes on."""
    dataset_dir = neuralls_settings.processed_dir / "solutions"
    dataset_dir.parent.mkdir(parents=True)
    single_matrix_dataset.rename(dataset_dir)
    pin_test_fold(dataset_dir, (0, 1))
    wrong_length_rhs = tmp_path / "rhs-of-length-3.npy"
    np.save(wrong_length_rhs, np.ones(3))

    experiments_config = tmp_path / "experiments.toml"
    payload: dict[str, object] = {
        "comparison_baseline": {
            "rtol": 1.0e-6,
            "atol": 1.0e-14,
            "max_iterations": 10,
            "stopping_criterion": "residual_norm",
            "m_max": 20,
            "system_scaling": {"kind": "none"},
            "preconditioners": [{"name": "identity", "type": "identity"}],
        },
        "datasets": [{"path": "datasets/solutions.toml"}],
        "comparisons": [
            {"id": "fits", "matrix_dataset": "solutions", "rhs_source": {"kind": "gaussian"}},
            {
                "id": "too-long",
                "matrix_dataset": "solutions",
                "rhs_source": {
                    "kind": "raw_rhs",
                    "path": str(wrong_length_rhs),
                    "row_kind": "standard",
                },
            },
        ],
    }
    (tmp_path / "datasets").mkdir(exist_ok=True)
    write_dataset_config(tmp_path / "datasets" / "solutions.toml", "solutions")
    with experiments_config.open("wb") as fh:
        tomli_w.dump(payload, fh)

    outcomes = run_comparison_batch(
        CaseConfigPath.resolve(experiments_config),
        ComparisonParams(),
        neuralls_settings,
        tracking=fake_tracking,
    )

    by_id = {outcome.comparison_id: outcome for outcome in outcomes}
    assert isinstance(by_id["fits"], ComparisonCompleted)
    assert isinstance(by_id["too-long"], ComparisonEntryFailed)


@pytest.mark.usefixtures("stub_input_gate", "stub_setup_tracking")
def test_the_session_run_logs_the_runtime_environment_once(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    single_matrix_dataset: Path,
    pin_test_fold: Callable[[Path, tuple[int, ...]], None],
    fake_tracking: RecordingTrackingServices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every timing of a session shares one environment, so it is a param of the session run."""
    monkeypatch.setattr(
        comparison_batch, "collect_runtime_environment", lambda device: SESSION_ENVIRONMENT
    )
    dataset_dir = neuralls_settings.processed_dir / "solutions"
    dataset_dir.parent.mkdir(parents=True)
    single_matrix_dataset.rename(dataset_dir)
    pin_test_fold(dataset_dir, (0, 1))
    experiments_config = tmp_path / "experiments.toml"
    write_experiments_config(experiments_config, with_comparisons=True)

    run_comparison_batch(
        CaseConfigPath.resolve(experiments_config),
        ComparisonParams(),
        neuralls_settings,
        tracking=fake_tracking,
    )

    [session] = fake_tracking.runs.sessions
    assert session.environments == [SESSION_ENVIRONMENT]
