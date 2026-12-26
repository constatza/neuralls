"""A compare unit loads a trained model from its checkpoint and fit record, never a tracking store.

A ``train`` assignment's method is built from the files its ``train-*`` stage writes: the fit
record in the checkout and the archived checkpoint it names. Loading the network is
dlkit's (its own tests), so the build of the neural method is stood in for by an identity; what
is under test is the checkpoint compare hands it, the fit cost its result records, and the
refusal to run a model whose checkpoint is missing or is not the one its record names.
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

from neuralls.composition.assignments.compare_inputs import MissingCompareInputsError
from neuralls.composition.assignments.comparison_batch import run_comparison_batch
from neuralls.composition.comparison import _preconditioner_setup, comparison_run
from neuralls.composition.comparison.trained_methods import StaleFitReason, StaleFitRecordError
from neuralls.composition.preconditioners.trained_checkpoints import TrainedCheckpoints
from neuralls.domain.solver.models.cost import FitFolds, Known
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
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
from neuralls.platform.storage.manifest_io import read_dataset_stamp
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    TrainedModels,
    checkpoint_md5,
    write_fit_record,
)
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
def archive(tmp_path: Path) -> CheckpointArchive:
    """The machine's checkpoint archive."""
    return CheckpointArchive(tmp_path / "archive")


@pytest.fixture
def archived_settings(
    neuralls_settings: NeurallsSettings, archive: CheckpointArchive
) -> NeurallsSettings:
    """`neuralls_settings` with the root of ``archive``."""
    return neuralls_settings.model_copy(update={"archive_dir": archive.root})


@pytest.fixture
def trained_checkpoint(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    archive: CheckpointArchive,
) -> Path:
    """The assignment's checkpoint, archived copy and fit record, as its train stage writes them."""
    models = TrainedModels(case_path.key, neuralls_settings.output_dir, checkout)
    files = models.files(ASSIGNMENT)
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"checkpoint")
    archive.keep(files.checkpoint, checkpoint_md5(files.checkpoint))
    training = neuralls_settings.processed_dir / "training"
    write_fit_record(
        files.fit_record,
        FitRecord(
            wall_time_s=TRAINING_WALL_TIME_S,
            dataset=DatasetId("training"),
            folds=FitFolds.TRAIN_AND_VALIDATION,
            data_digest=read_dataset_stamp(training).data,
            split_digest=content_digest(training / "split.json"),
            extra_feature_names=(),
            checkpoint=checkpoint_md5(files.checkpoint),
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
def loaded_checkpoints(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record the checkpoint each neural preload is handed; build an identity in its place."""
    loaded: list[Path] = []
    identity = parse_preconditioner_config({"type": "identity"})
    original_build = comparison_run._build_scheduled

    def preload(
        config: PreconditionerConfig,
        matrix: torch.Tensor,
        store: object,
        loaders: object,
        trained: TrainedCheckpoints,
    ) -> None:
        assert isinstance(config, NeuralPreconditionerConfig)
        loaded.append(trained.of(config))

    def build(
        service: object, matrix: torch.Tensor, config: PreconditionerConfig
    ) -> Preconditioner:
        if isinstance(config, NeuralPreconditionerConfig):
            return original_build(service, matrix, identity)
        return original_build(service, matrix, config)

    monkeypatch.setattr(_preconditioner_setup, "preload_checkpoints", preload)
    monkeypatch.setattr(comparison_run, "_build_scheduled", build)
    return loaded


@pytest.mark.usefixtures("no_tracking_store")
def test_a_trained_assignment_is_built_from_its_archived_checkpoint_and_charged_its_recorded_fit(
    case_path: CaseConfigPath,
    archived_settings: NeurallsSettings,
    archive: CheckpointArchive,
    trained_checkpoint: Path,
    loaded_checkpoints: list[Path],
) -> None:
    (compared,) = run_comparison_batch(case_path, archived_settings)

    assert compared.outcome == MethodCompleted()
    assert set(loaded_checkpoints) == {archive.path(checkpoint_md5(trained_checkpoint))}
    stored = read_result_directory(ResultDirectory(compared.directory))
    assert isinstance(stored, CompletedResult)
    assert stored.method.fit == Known(TRAINING_WALL_TIME_S, None, CostProvenance.HISTORICAL)


def _remove(checkpoint: Path) -> None:
    checkpoint.unlink()


def _overwrite(checkpoint: Path) -> None:
    checkpoint.write_bytes(b"another training")


@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.parametrize(
    ("change", "error", "fields"),
    [
        pytest.param(
            _remove,
            MissingCompareInputsError,
            lambda checkpoint: {"missing": (checkpoint,)},
            id="missing-checkpoint",
        ),
        pytest.param(
            _overwrite,
            StaleFitRecordError,
            lambda checkpoint: {
                "reason": StaleFitReason.OTHER_CHECKPOINT,
                "assignment": ASSIGNMENT,
            },
            id="checkpoint-of-another-training",
        ),
    ],
)
def test_a_checkpoint_that_is_not_the_recorded_one_is_refused_before_anything_runs(
    case_path: CaseConfigPath,
    archived_settings: NeurallsSettings,
    trained_checkpoint: Path,
    loaded_checkpoints: list[Path],
    change: Callable[[Path], None],
    error: type[Exception],
    fields: Callable[[Path], dict[str, object]],
) -> None:
    change(trained_checkpoint)

    with pytest.raises(error) as refused:
        run_comparison_batch(case_path, archived_settings)

    expected = fields(trained_checkpoint)
    assert {name: getattr(refused.value, name) for name in expected} == expected
    assert loaded_checkpoints == []
