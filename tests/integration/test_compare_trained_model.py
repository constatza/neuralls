"""A compare unit loads a trained model from its checkpoint and fit record, never a tracking store.

A ``train`` assignment's method is built from the files its ``train-*`` stage writes: the
checkpoint under the output root and the fit record in the checkout. Loading the network is
dlkit's (its own tests), so the build of the neural method is stood in for by an identity; what
is under test is the config compare hands it and the fit cost its result records.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import tomli_w
import torch
from dlkit.infrastructure.io.index import save_split_indices
from dlkit.infrastructure.types.split import IndexSplit
from mlflow.tracking import MlflowClient
from tests.comparison_support import write_dataset_config
from torchalg.preconditioners.base import Preconditioner

from neuralls.composition.assignments.comparison_batch import run_comparison_batch
from neuralls.composition.comparison import comparison_run
from neuralls.composition.comparison._preconditioner_setup import PreconditionerService
from neuralls.domain.solver.models.cost import FitFolds, FitRecord, Known, Untracked
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    PreconditionerConfig,
    parse_preconditioner_config,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.method_outcome import MethodCompleted
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    ResultDirectory,
    read_result_directory,
)
from neuralls.platform.storage.trained_model import TrainedModels, write_fit_record
from neuralls.shared.digest import content_digest
from neuralls.shared.types import AssignmentId, CostProvenance, DatasetId

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("stub_input_gate")]

ASSIGNMENT = AssignmentId("net")
TRAINING_WALL_TIME_S = 12.5
TRAIN_JOB = {
    "run": {"type": "train", "seed": 42, "precision": "64"},
    "model": {
        "class": "ScaleEquivariantFFNN",
        "module_path": "dlkit.nn",
        "hidden_size": 2,
        "num_layers": 1,
    },
    "data": {"class": "FlexibleDataset", "module": {"class": "ArrayDataModule"}},
    "training": {"trainer": {"max_epochs": 1, "accelerator": "cpu"}},
}
CASE = {
    "comparison_baseline": {
        "rtol": 1e-6,
        "atol": 1e-14,
        "max_iterations": 20,
        "stopping_criterion": "residual_norm",
        "m_max": 5,
        "system_scaling": {"kind": "none"},
    },
    "datasets": [{"path": "datasets/solutions.toml"}, {"path": "datasets/training.toml"}],
    "jobs": [{"id": "train", "path": "jobs/train.toml", "architecture": "Tiny Net"}],
    "assignments": [{"id": str(ASSIGNMENT), "dataset": "training", "job": "train"}],
    "comparison_sweeps": [
        {
            "id_prefix": "sweep",
            "matrix_dataset": "solutions",
            "rhs_source": {"kind": "gaussian"},
            "rhs_count": 1,
            "seed": 42,
            "selector": {"kind": "first_n", "n": 1},
        }
    ],
}
"""One neural method, the assignment's, over one held-out matrix of ``solutions``."""


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    return root


@pytest.fixture
def case_path(
    checkout: Path,
    neuralls_settings: NeurallsSettings,
    sparse_id_dataset: Path,
    single_matrix_dataset: Path,
    pin_test_fold: Callable[[Path, tuple[int, ...]], None],
) -> CaseConfigPath:
    """``cases/net.toml`` of the checkout: solved on ``solutions``, trained on ``training``."""
    neuralls_settings.processed_dir.mkdir(parents=True, exist_ok=True)
    solutions = neuralls_settings.processed_dir / "solutions"
    sparse_id_dataset.rename(solutions)
    pin_test_fold(solutions, (0, 1, 2, 3))
    training = neuralls_settings.processed_dir / "training"
    single_matrix_dataset.rename(training)
    save_split_indices(
        IndexSplit(train=(0, 1), validation=(2,), test=(3,), predict=None),
        training / "split.json",
    )
    case_dir = checkout / "cases"
    (case_dir / "datasets").mkdir(parents=True)
    (case_dir / "jobs").mkdir()
    write_dataset_config(case_dir / "datasets" / "solutions.toml", "solutions")
    write_dataset_config(case_dir / "datasets" / "training.toml", "training")
    (case_dir / "jobs" / "train.toml").write_text(tomli_w.dumps(TRAIN_JOB), encoding="utf-8")
    path = case_dir / "net.toml"
    path.write_text(tomli_w.dumps(CASE), encoding="utf-8")
    return CaseConfigPath.resolve(path)


@pytest.fixture
def trained_checkpoint(
    checkout: Path, case_path: CaseConfigPath, neuralls_settings: NeurallsSettings
) -> Path:
    """The assignment's checkpoint and fit record, where its train stage writes them."""
    models = TrainedModels(case_path.key, neuralls_settings.output_dir, checkout)
    files = models.files(ASSIGNMENT)
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"checkpoint")
    training = neuralls_settings.processed_dir / "training"
    write_fit_record(
        files.fit_record,
        FitRecord(
            wall_time_s=TRAINING_WALL_TIME_S,
            dataset=DatasetId("training"),
            folds=FitFolds.TRAIN_AND_VALIDATION,
            split_digest=content_digest(training / "split.json"),
            extra_feature_names=(),
            tracking=Untracked(),
        ),
    )
    return files.checkpoint


@pytest.fixture
def no_tracking_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any attempt to open a tracking store."""

    def no_store(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("compare must not open a tracking store")

    monkeypatch.setattr(MlflowClient, "__init__", no_store)


@pytest.fixture
def built_neural_configs(monkeypatch: pytest.MonkeyPatch) -> list[NeuralPreconditionerConfig]:
    """Record each neural config compare preloads and builds; build an identity in its place."""
    built: list[NeuralPreconditionerConfig] = []
    identity = parse_preconditioner_config({"type": "identity"})
    original_preload = PreconditionerService.preload
    original_build = comparison_run._build_scheduled

    def preload(
        service: PreconditionerService, matrix: torch.Tensor, config: PreconditionerConfig
    ) -> None:
        if isinstance(config, NeuralPreconditionerConfig):
            built.append(config)
            return
        original_preload(service, matrix, config)

    def build(
        service: PreconditionerService, matrix: torch.Tensor, config: PreconditionerConfig
    ) -> Preconditioner:
        if isinstance(config, NeuralPreconditionerConfig):
            built.append(config)
            return original_build(service, matrix, identity)
        return original_build(service, matrix, config)

    monkeypatch.setattr(PreconditionerService, "preload", preload)
    monkeypatch.setattr(comparison_run, "_build_scheduled", build)
    return built


@pytest.mark.usefixtures("no_tracking_store")
def test_a_trained_assignment_is_built_from_its_checkpoint_and_charged_its_recorded_fit(
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    trained_checkpoint: Path,
    built_neural_configs: list[NeuralPreconditionerConfig],
) -> None:
    (compared,) = run_comparison_batch(case_path, neuralls_settings)

    assert compared.outcome == MethodCompleted()
    assert built_neural_configs
    assert {config.resolved_checkpoint_path for config in built_neural_configs} == {
        trained_checkpoint
    }
    stored = read_result_directory(ResultDirectory(compared.directory))
    assert isinstance(stored, CompletedResult)
    assert stored.method.fit == Known(TRAINING_WALL_TIME_S, None, CostProvenance.HISTORICAL)
