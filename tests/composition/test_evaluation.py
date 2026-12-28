"""Tests for eval-only workflow assembly."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from dlkit.common import ChildFailure, ChildSuccess
from dlkit.infrastructure.config.factories import load_job
from dlkit.infrastructure.config.job_config import InferenceJobConfig, TrainingJobConfig

from neuralls.composition.assignments.evaluation import (
    eval_batch,
)
from neuralls.composition.assignments.evaluation_prepare import (
    EvaluationInputs,
    MissingEvaluationInputsError,
    PreparedEvaluation,
    _as_inference_job,
    _with_eval_runtime_dataset,
    evaluation_inputs,
    prepare_evaluation_settings,
)
from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.composition.comparison.trained_methods import StaleFitReason, StaleFitRecordError
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.dataset_entries import entry_from_path
from neuralls.platform.config.loaders.case_file import load_case_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import AssignmentEntry
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.trained_model import (
    TrainedModelFiles,
    TrainedModels,
    checkpoint_archive,
    checkpoint_md5,
    write_fit_record,
)
from neuralls.shared.digest import content_digest, parse_digest
from neuralls.shared.types import AssignmentId, DatasetId
from tests.comparison_support import write_dataset_config
from tests.dataset_support import write_stamped_manifest
from tests.fakes.mlflow_client import FAKE_STORE

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")

DATA_DIGEST = parse_digest("sha256:" + "d" * 64)
"""The digest the manifest of the assignment's dataset records of its arrays."""

_MINIMAL_TRAINING_JOB_TOML = """
[run]
type = "train"

[model]
name = "ScaleEquivariantEmbeddedFactorizedFFNN"
num_layers = 1
activation = "gelu"

[data]
name = "FlexibleDataset"
batch_size = 4

[data.module]
name = "ArrayDataModule"
module_path = "dlkit.engine.adapters.lightning.datamodules"

[training]
"""


@pytest.fixture
def minimal_training_job(tmp_path: Path) -> TrainingJobConfig:
    """Self-contained training job config, independent of any repo config file."""
    job_path = tmp_path / "minimal-job.toml"
    job_path.write_text(_MINIMAL_TRAINING_JOB_TOML, encoding="utf-8")
    job = load_job(job_path)
    assert isinstance(job, TrainingJobConfig)
    return job


@pytest.fixture
def eval_inputs() -> EvaluationInputs:
    """An assignment's evaluation inputs; only identifiers, nothing is read."""
    return EvaluationInputs(
        job_config_path=Path("jobs/ffnn.toml"),
        data_source=DatasetFile(Path("datasets/test-solutions.toml")),
        checkpoint=Path("output/models/case/config/a1/model.ckpt"),
        fit_record=Path("fits/case/config/a1.toml"),
        split_file=Path("processed/test-solutions/split.json"),
    )


def _write_split(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "train": [0, 1],
                "validation": [2],
                "test": [3],
                "predict": [],
            }
        ),
        encoding="utf-8",
    )


def test_eval_materialization_injects_split_file_and_array_datamodule(
    tmp_path: Path, minimal_training_job: TrainingJobConfig
) -> None:
    job = minimal_training_job
    split_file = tmp_path / "split.json"
    checkpoint = tmp_path / "model.ckpt"
    rhs = tmp_path / "rhs.npy"
    solution = tmp_path / "solutions.npy"
    matrix = tmp_path / "matrix.npy"
    _write_split(split_file)
    checkpoint.write_bytes(b"checkpoint")
    np.save(rhs, np.zeros((4, 3)))
    np.save(solution, np.ones((4, 3)))
    np.save(matrix, np.eye(3))
    contract = default_training_dataset_contract()
    features = [
        entry_from_path(
            rhs,
            name=contract.primary_input_name,
            model_input=True,
            role="feature",
        ),
        entry_from_path(
            matrix,
            name=contract.matrix_input_name,
            model_input=False,
            role="feature",
        ),
    ]
    targets = [
        entry_from_path(
            solution,
            name=contract.target_name,
            model_input=False,
            role="target",
        )
    ]

    eval_job = _with_eval_runtime_dataset(
        job,
        split_file=split_file,
        checkpoint_path=checkpoint,
        features=features,
        targets=targets,
        dataset_format="hdf5",
    )
    inference_job = _as_inference_job(eval_job)
    assert inference_job.data is not None
    assert inference_job.data.module is not None
    assert inference_job.data.splits is not None

    assert isinstance(inference_job, InferenceJobConfig)
    assert inference_job.run.type == "predict"
    assert inference_job.model.checkpoint == str(checkpoint)
    assert inference_job.data.splits.filepath == split_file
    assert inference_job.data.module.name == "ArrayDataModule"
    assert inference_job.data.module.module_path == "dlkit.engine.adapters.lightning.datamodules"
    assert [entry.name for entry in inference_job.data.features] == ["x", "matrix"]
    assert [entry.name for entry in inference_job.data.targets] == ["y"]


def test_eval_child_settings_track_to_the_session_store(
    minimal_training_job: TrainingJobConfig,
    training_presentation: TrainingPresentation,
    eval_inputs: EvaluationInputs,
) -> None:
    """Each eval child's dlkit settings name the session's store: dlkit reads no other."""
    with (
        patch(
            "neuralls.composition.assignments.evaluation_prepare.evaluation_inputs",
            return_value=eval_inputs,
        ),
        patch(
            "neuralls.composition.assignments.evaluation_prepare._materialize_inference_settings",
            return_value=_as_inference_job(
                minimal_training_job.patch({"model": {"checkpoint": "model.ckpt"}})
            ),
        ),
    ):
        prepared = prepare_evaluation_settings(
            cfg=MagicMock(),
            configs_dir=Path("configs"),
            settings=MagicMock(),
            assignment=AssignmentEntry(id="a1", dataset="d1", job="j1"),
            presentation=training_presentation,
            output_root=Path("output"),
            experiment_name="case/config",
            tracking_store=FAKE_STORE,
            models=MagicMock(),
        )

    tracking = prepared.inference_settings.tracking
    assert (tracking.backend, tracking.uri) == ("mlflow", FAKE_STORE.uri)


_TWO_ASSIGNMENT_CASE_TOML = """\
[[jobs]]
id = "ffnn"
path = "jobs/ffnn.toml"

[[jobs]]
id = "pod"
path = "jobs/pod.toml"

[[datasets]]
path = "datasets/test-solutions.toml"

[[assignments]]
id = "assign-ok"
job = "ffnn"
dataset = "test-solutions"

[[assignments]]
id = "assign-fail"
job = "ffnn"
dataset = "test-solutions"

[[assignments]]
id = "assign-pod"
job = "pod"
dataset = "test-solutions"
"""


@pytest.fixture
def two_assignment_case_config(tmp_path: Path) -> Path:
    """Case config TOML, in a checkout, with two eval assignments and a POD one eval leaves out."""
    (tmp_path / ".git").mkdir()
    path = tmp_path / "case.toml"
    path.write_text(_TWO_ASSIGNMENT_CASE_TOML, encoding="utf-8")
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "ffnn.toml").write_text(_MINIMAL_TRAINING_JOB_TOML, encoding="utf-8")
    (tmp_path / "jobs" / "pod.toml").write_text(
        '[run]\ntype = "pod"\n\n[pod]\nrank = 4\n', encoding="utf-8"
    )
    (tmp_path / "datasets").mkdir()
    write_dataset_config(tmp_path / "datasets" / "test-solutions.toml", "test-solutions")
    return path


def _fake_prepared_evaluation(
    tmp_path: Path,
    assignment_id: str,
    presentation: TrainingPresentation,
    inputs: EvaluationInputs,
) -> PreparedEvaluation:
    """A real ``PreparedEvaluation`` whose settings resolution was skipped."""
    return PreparedEvaluation(
        inference_settings=MagicMock(),
        assignment=AssignmentEntry(id=assignment_id, dataset="d1", job="j1"),
        presentation=presentation,
        inputs=inputs,
        output_root=tmp_path,
    )


def test_one_failed_evaluation_keeps_the_others_and_fails_the_session(
    two_assignment_case_config: Path,
    tmp_path: Path,
    neuralls_settings,
    training_presentation: TrainingPresentation,
    eval_inputs: EvaluationInputs,
    split_file: Path,
    dataset_presentation: DatasetPresentation,
) -> None:
    """A child that fails in the sweep is reported failed; the other's result is kept."""
    cfg = load_case_config(two_assignment_case_config, neuralls_settings)
    write_stamped_manifest(split_file.parent, dataset_presentation, DATA_DIGEST)
    inputs = replace(eval_inputs, split_file=split_file)
    fake_result = SimpleNamespace(mlflow_run_id="eval-1", metrics={"mae": 0.1}, figures={})
    sweep_result = SimpleNamespace(
        parent_run_id="parent-run-1",
        children=(
            ChildSuccess(
                child_id="assign-ok", label="assign-ok", run_id="eval-1", result=fake_result
            ),
            ChildFailure(
                child_id="assign-fail",
                label="assign-fail",
                exception_type="RuntimeError",
                message="boom",
                run_id=None,
                stage=None,
            ),
        ),
    )

    def _fake_prepare(*, assignment, **kwargs):
        return _fake_prepared_evaluation(tmp_path, assignment.id, training_presentation, inputs)

    with (
        patch(
            "neuralls.composition.assignments.evaluation.training_presentations",
            return_value={
                "assign-ok": training_presentation,
                "assign-fail": training_presentation,
            },
        ),
        patch(
            "neuralls.composition.assignments.evaluation_prepare.prepare_evaluation_settings",
            side_effect=_fake_prepare,
        ),
        patch(
            "neuralls.composition.assignments.evaluation.run_multirun_spec",
            return_value=sweep_result,
        ),
        patch("neuralls.composition.assignments.evaluation.terminate_run") as finalize,
    ):
        batch = eval_batch(
            cfg=cfg,
            settings=neuralls_settings,
            case_config_path=CaseConfigPath.resolve(two_assignment_case_config),
            tracking=MagicMock(),
        )

    assert ([result.assignment_id for result in batch.results], batch.failed) == (
        ["assign-ok"],
        ("assign-fail",),
    )
    assert finalize.call_args.kwargs["status"] == "FAILED"


@pytest.fixture
def trained_models(
    two_assignment_case_config: Path, neuralls_settings: NeurallsSettings
) -> TrainedModels:
    """Where the case's trained models lie: nothing is trained yet."""
    return TrainedModels(
        CaseConfigPath.resolve(two_assignment_case_config).key,
        neuralls_settings.output_dir,
        two_assignment_case_config.parent,
    )


def _evaluation_inputs_of_first_assignment(
    case_config: Path, settings: NeurallsSettings, models: TrainedModels
) -> EvaluationInputs:
    cfg = load_case_config(case_config, settings)
    with patch(
        "neuralls.composition.assignments.evaluation_prepare.dataset_directory",
        return_value=settings.processed_dir / "test-solutions",
    ):
        return evaluation_inputs(
            cfg.assignments[0],
            cfg=cfg,
            configs_dir=case_config.parent,
            settings=settings,
            models=models,
        )


def test_an_untrained_assignment_is_refused_naming_its_missing_files(
    two_assignment_case_config: Path,
    neuralls_settings: NeurallsSettings,
    trained_models: TrainedModels,
) -> None:
    with pytest.raises(MissingEvaluationInputsError) as missing:
        _evaluation_inputs_of_first_assignment(
            two_assignment_case_config, neuralls_settings, trained_models
        )

    files = trained_models.files(AssignmentId("assign-ok"))
    assert (missing.value.assignment, missing.value.missing) == (
        "assign-ok",
        (
            files.checkpoint,
            files.fit_record,
            neuralls_settings.processed_dir / "test-solutions" / "split.json",
        ),
    )


@pytest.fixture
def archived_settings(tmp_path: Path, neuralls_settings: NeurallsSettings) -> NeurallsSettings:
    """`neuralls_settings` with an empty checkpoint archive."""
    return neuralls_settings.model_copy(update={"archive_dir": tmp_path / "archive"})


@pytest.fixture
def split_file(neuralls_settings: NeurallsSettings) -> Path:
    """The pinned split of the dataset the assignment trains on."""
    path = neuralls_settings.processed_dir / "test-solutions" / "split.json"
    path.parent.mkdir(parents=True)
    _write_split(path)
    return path


@pytest.fixture
def trained_files(
    trained_models: TrainedModels, split_file: Path, dataset_presentation: DatasetPresentation
) -> TrainedModelFiles:
    """The assignment's checkpoint and its fit record, whose checkpoint is not archived."""
    write_stamped_manifest(split_file.parent, dataset_presentation, DATA_DIGEST)
    files = trained_models.files(AssignmentId("assign-ok"))
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"weights")
    write_fit_record(
        files.fit_record,
        FitRecord(
            wall_time_s=1.0,
            dataset=DatasetId("test-solutions"),
            folds=FitFolds.TRAIN_AND_VALIDATION,
            data_digest=DATA_DIGEST,
            split_digest=content_digest(split_file),
            extra_feature_names=(),
            checkpoint=checkpoint_md5(files.checkpoint),
            tracking=Untracked(),
        ),
    )
    return files


def test_a_trained_assignment_is_evaluated_from_its_archived_checkpoint(
    two_assignment_case_config: Path,
    archived_settings: NeurallsSettings,
    trained_models: TrainedModels,
    trained_files: TrainedModelFiles,
) -> None:
    """Another checkout's training may replace ``model.ckpt`` after the check."""
    archived = checkpoint_archive(archived_settings).keep(
        trained_files.checkpoint, checkpoint_md5(trained_files.checkpoint)
    )

    inputs = _evaluation_inputs_of_first_assignment(
        two_assignment_case_config, archived_settings, trained_models
    )

    assert inputs.checkpoint == archived


def _change_split(split_file: Path) -> None:
    split_file.write_text('{"train": [3], "validation": [], "test": [0]}', encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        # Its test fold may hold systems the model trained on.
        (_change_split, StaleFitReason.OTHER_SPLIT),
        (lambda _split_file: None, StaleFitReason.NOT_ARCHIVED),
    ],
    ids=["other-split", "not-archived"],
)
def test_a_stale_model_is_never_evaluated(
    two_assignment_case_config: Path,
    archived_settings: NeurallsSettings,
    trained_models: TrainedModels,
    trained_files: TrainedModelFiles,
    split_file: Path,
    change: Callable[[Path], None],
    reason: StaleFitReason,
) -> None:
    change(split_file)

    with pytest.raises(StaleFitRecordError) as stale:
        _evaluation_inputs_of_first_assignment(
            two_assignment_case_config, archived_settings, trained_models
        )

    assert (stale.value.reason, stale.value.assignment) == (reason, "assign-ok")
