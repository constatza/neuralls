"""``neuralls train`` of a case on disk: its one unit's checkpoint and fit record written.

dlkit's sweep is stood in for by one that reports its child through the lifecycle hooks and
leaves a checkpoint in the job's workspace, as a finished training does; settings preparation is
stood in for too, so no network is built. Everything neuralls does around them is real: the
case, dataset and job files, the unit's inputs, the session run spec, finalization.
"""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from unittest.mock import patch

import numpy as np
import pytest
import tomli_w
from dlkit.common import ChildPlannedEvent, ChildSuccess
from dlkit.common.results import MultiRunResult
from dlkit.common.results import TrainingResult as DlkitTrainingResult
from dlkit.engine.workflows.multi_run import MultiRunSpec
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.composition.assignments.training import PreparedTraining
from neuralls.composition.assignments.training_batch import Trained, train_case
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.composition.tracking.run_specs import training_run_name
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.loaders import TRACKING_CONFIG
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.workspace import AssignmentWorkspace
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import parse_tracking_store
from neuralls.platform.storage.trained_model import (
    TrainedModels,
    checkpoint_archive,
    checkpoint_md5,
    read_fit_record,
)
from neuralls.platform.tracking.mlflow import MlflowRunConfig
from neuralls.shared.digest import content_digest
from neuralls.shared.types import AssignmentId, DatasetId

_MODULE = "neuralls.composition.assignments.training_batch"
ASSIGNMENT = AssignmentId("net")
DATASET = "test_data_gen"
CHECKPOINT_BYTES = b"weights"


def _write_training_job_config(path: Path, *, experiment_name: str) -> None:
    """Write a minimal training job config in the new DLKit job schema."""
    job_config = {
        "run": {
            "type": "train",
            "seed": 42,
            "precision": "64",
        },
        "experiment": {
            "name": experiment_name,
        },
        "model": {
            "class": "ScaleEquivariantFFNN",
            "module_path": "dlkit.nn",
            "hidden_size": 2,
            "num_layers": 1,
        },
        "data": {
            "class": "FlexibleDataset",
            "module": {"class": "ArrayDataModule"},
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "shuffle": True,
        },
        "training": {
            "trainer": {
                "max_epochs": 1,
                "accelerator": "cpu",
                "enable_checkpointing": True,
                "num_sanity_val_steps": 0,
                "limit_train_batches": 1,
                "limit_val_batches": 1,
                "callbacks": [
                    {
                        "name": "ModelCheckpoint",
                        "filename": "test_ckpt",
                        "monitor": "val/loss",
                        "save_top_k": 1,
                        "every_n_epochs": 1,
                        "enable_version_counter": False,
                    }
                ],
            },
            "optimizer": {
                "default_optimizer": {"lr": 1e-3, "name": "AdamW"},
                "default_scheduler": {
                    "name": "ReduceLROnPlateau",
                    "factor": 0.5,
                    "patience": 5,
                    "min_lr": 1e-6,
                },
            },
            "metrics": [
                {
                    "name": "RelativeVectorNormError",
                    "module_path": "dlkit.domain.metrics",
                    "norm_ord": 2,
                    "vector_dim": -1,
                }
            ],
        },
    }
    with open(path, "wb") as f:
        tomli_w.dump(job_config, f)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A git checkout holding the case configs and the shared tracking config."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    tracking_config = root.joinpath(*TRACKING_CONFIG.parts)
    tracking_config.parent.mkdir(parents=True)
    tracking_config.write_text('[tracking]\nbackend = "mlflow"\n', encoding="utf-8")
    return root


@pytest.fixture
def case_path(
    checkout: Path, tmp_path: Path, neuralls_settings: NeurallsSettings
) -> CaseConfigPath:
    """``cases/train.toml``: one assignment training a tiny network on a generated dataset."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rng = np.random.default_rng(0)
    matrix = rng.random((3, 3))
    np.savetxt(raw_dir / "matrix.txt", matrix.T @ matrix + np.eye(3))
    np.savetxt(raw_dir / "rhs.txt", rng.random(3))
    case_dir = checkout / "cases"
    (case_dir / "datasets").mkdir(parents=True)
    (case_dir / "jobs").mkdir()
    data_config_path = case_dir / "datasets" / f"{DATASET}.toml"
    data_config_path.write_text(
        tomli_w.dumps(
            {
                "id": DATASET,
                "source": {
                    "matrix_path": str(raw_dir / "matrix.txt"),
                    "rhs_path": str(raw_dir / "rhs.txt"),
                    "problem": "Test problem",
                },
                "generation": {
                    "scaling": {"kind": "none"},
                    "seed": 42,
                    "strategy": [{"name": "random", "samples": 4}],
                },
                "output": {"data_dir": str(neuralls_settings.processed_dir)},
            }
        ),
        encoding="utf-8",
    )
    process_data_from_config(
        DatasetFile(data_config_path), neuralls_settings, InMemoryGenerationTimingStore()
    )
    _write_training_job_config(case_dir / "jobs" / "net.toml", experiment_name="net")
    path = case_dir / "train.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "datasets": [{"path": f"datasets/{DATASET}.toml"}],
                "jobs": [{"id": "net", "path": "jobs/net.toml"}],
                "assignments": [{"id": str(ASSIGNMENT), "dataset": DATASET, "job": "net"}],
            }
        ),
        encoding="utf-8",
    )
    return CaseConfigPath.resolve(path)


@pytest.fixture
def prepared(tmp_path: Path, training_presentation: TrainingPresentation) -> PreparedTraining:
    """The assignment's prepared training, its workspace in ``tmp_path``."""
    workspace = AssignmentWorkspace(
        dataset_id=DATASET,
        run_id="net",
        root_dir=tmp_path / "workspace",
        data_dir=tmp_path / "workspace" / "data",
    )
    return PreparedTraining(
        workflow_settings=SimpleNamespace(data=None),
        run_config=MlflowRunConfig(
            experiment_name="cases/train",
            name=training_run_name(training_presentation, include_timestamp=False),
            tags={},
            workspace_root=workspace.root_dir,
        ),
        tracking_store=parse_tracking_store("http://unused.test:5000"),
        tmp_path=workspace.root_dir,
        workspace=workspace,
        assignment=SimpleNamespace(spec=SimpleNamespace(assignment_id=ASSIGNMENT)),
        presentation=training_presentation,
        contract=default_training_dataset_contract(),
    )


class _ChildHooks(Protocol):
    """The two hooks `train_unit` reports a sweep child's dispatch and end through."""

    on_child_planned: Callable[[ChildPlannedEvent], None]
    on_child_completed: Callable[[ChildSuccess], None]


def _finished_sweep(prepared: PreparedTraining) -> Callable[..., MultiRunResult]:
    """A sweep that dispatches its one child through the hooks and leaves its checkpoint."""

    def run(spec: MultiRunSpec, *, hooks: _ChildHooks) -> MultiRunResult:
        (child,) = spec.children
        hooks.on_child_planned(
            ChildPlannedEvent(
                child_id=child.id,
                label=child.label,
                run_name="net",
                tags={},
                params={},
                metadata={},
            )
        )
        prepared.workspace.checkpoint_dir.mkdir(parents=True)
        (prepared.workspace.checkpoint_dir / "epoch.ckpt").write_bytes(CHECKPOINT_BYTES)
        success = ChildSuccess(
            child_id=child.id,
            label=child.label,
            run_id=None,
            result=DlkitTrainingResult(
                model_state=None, metrics={}, artifacts={}, duration_seconds=0.0
            ),
        )
        hooks.on_child_completed(success)
        return MultiRunResult(parent_run_id="parent", children=(success,))

    return run


@pytest.fixture
def archived_settings(neuralls_settings: NeurallsSettings, tmp_path: Path) -> NeurallsSettings:
    """`neuralls_settings` with the checkpoint archive root training keeps every model in."""
    return neuralls_settings.model_copy(update={"archive_dir": tmp_path / "archive"})


def test_training_a_case_writes_each_unit_checkpoint_and_fit_record(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    archived_settings: NeurallsSettings,
    prepared: PreparedTraining,
    training_presentation: TrainingPresentation,
    mlflow_tracking_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow_tracking_uri)
    with (
        # The test session's own DLKIT_* isolation variables; their refusal is tested alone.
        patch(f"{_MODULE}.require_no_dlkit_overrides"),
        patch(
            f"{_MODULE}.training_presentations",
            return_value={ASSIGNMENT: training_presentation},
        ),
        patch(f"{_MODULE}.prepare_training_settings", return_value=prepared) as prepare,
        patch(f"{_MODULE}.run_multirun_spec", side_effect=_finished_sweep(prepared)),
        patch(f"{_MODULE}.finalize_session_parent_run"),
    ):
        (outcome,) = train_case(case_path, archived_settings)

    files = TrainedModels(case_path.key, neuralls_settings.output_dir, checkout).files(ASSIGNMENT)
    dataset_dir = neuralls_settings.processed_dir / DATASET
    assert isinstance(outcome, Trained)
    assert outcome.record == FitRecord(
        wall_time_s=outcome.record.wall_time_s,
        dataset=DatasetId(DATASET),
        folds=FitFolds.TRAIN_AND_VALIDATION,
        split_digest=content_digest(dataset_dir / "split.json"),
        extra_feature_names=(),
        checkpoint=checkpoint_md5(files.checkpoint),
        tracking=Untracked(),
    )
    archive = checkpoint_archive(archived_settings)
    assert (
        outcome.files,
        files.checkpoint.read_bytes(),
        archive.path(outcome.record.checkpoint).read_bytes(),
        read_fit_record(files.fit_record),
    ) == (files, CHECKPOINT_BYTES, CHECKPOINT_BYTES, outcome.record)
    assert prepare.call_args.kwargs["experiment_name"] == case_path.key.experiment_name
