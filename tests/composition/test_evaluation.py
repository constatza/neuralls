"""Tests for eval-only workflow assembly."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from dlkit.common import ChildFailure, ChildSuccess
from dlkit.infrastructure.config.factories import load_job
from dlkit.infrastructure.config.job_config import InferenceJobConfig, TrainingJobConfig

from neuralls.composition.assignments.evaluation import (
    EvaluationBatchResult,
    EvaluationRunResult,
    _finalize_eval_child,
    _make_label_map,
    eval_batch,
)
from neuralls.composition.assignments.evaluation_metric_report import write_eval_metric_report
from neuralls.composition.assignments.evaluation_prepare import (
    EvaluationInputs,
    MissingEvaluationInputsError,
    PreparedEvaluation,
    _as_inference_job,
    _with_eval_runtime_dataset,
    evaluation_inputs,
    prepare_evaluation_settings,
    to_eval_run_spec,
)
from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.composition.comparison.trained_methods import StaleFitReason, StaleFitRecordError
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.dataset_entries import entry_from_path
from neuralls.platform.config.loaders import load_case_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import AssignmentEntry
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.trained_model import (
    TrainedModels,
    checkpoint_md5,
    write_fit_record,
)
from neuralls.platform.tracking.run_names import render_training_label
from neuralls.shared.digest import content_digest
from neuralls.shared.types import AssignmentId, DatasetId
from tests.fakes.mlflow_client import FAKE_STORE

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")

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


def test_write_eval_metric_report_accepts_plain_and_prefixed_metric(
    tmp_path: Path, training_presentation: TrainingPresentation
) -> None:
    batch = EvaluationBatchResult(
        results=[
            EvaluationRunResult(
                assignment_id="a1",
                presentation=training_presentation,
                evaluation_run_id="eval-1",
                metrics={"mae": 0.2, "eval/rmse": 0.4},
                checkpoint=tmp_path / "model.ckpt",
                split_file=tmp_path / "split.json",
                figures_dir=tmp_path / "figures",
            )
        ],
        failed=(),
        label_map={},
        output_dir=tmp_path,
        tracking_store=FAKE_STORE,
        parent_run_id="parent-run-1",
    )

    with patch("neuralls.platform.tracking.mlflow_client.MlflowClient") as mock_client_cls:
        client = mock_client_cls.return_value
        plotted = write_eval_metric_report(batch, metric="rmse")

    assert plotted is True
    logged_paths = {Path(call.args[1]).name for call in client.log_artifact.call_args_list}
    assert logged_paths == {"batch_eval_labels.json"}
    assert all(call.args[0] == "parent-run-1" for call in client.log_artifact.call_args_list)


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
    (tmp_path / "datasets" / "test-solutions.toml").write_text(
        'id = "test-solutions"\n', encoding="utf-8"
    )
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
) -> None:
    """A child that fails in the sweep is reported failed; the other's result is kept."""
    cfg = load_case_config(two_assignment_case_config, neuralls_settings)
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
        return _fake_prepared_evaluation(
            tmp_path, assignment.id, training_presentation, eval_inputs
        )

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
        patch(
            "neuralls.composition.assignments.evaluation.finalize_session_parent_run"
        ) as finalize,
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


def test_a_model_fit_on_another_split_is_never_evaluated(
    two_assignment_case_config: Path,
    neuralls_settings: NeurallsSettings,
    trained_models: TrainedModels,
) -> None:
    """Its test fold may hold systems the model trained on."""
    files = trained_models.files(AssignmentId("assign-ok"))
    split_file = neuralls_settings.processed_dir / "test-solutions" / "split.json"
    split_file.parent.mkdir(parents=True)
    _write_split(split_file)
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"weights")
    write_fit_record(
        files.fit_record,
        FitRecord(
            wall_time_s=1.0,
            dataset=DatasetId("test-solutions"),
            folds=FitFolds.TRAIN_AND_VALIDATION,
            split_digest=content_digest(split_file),
            extra_feature_names=(),
            checkpoint=checkpoint_md5(files.checkpoint),
            tracking=Untracked(),
        ),
    )
    split_file.write_text('{"train": [3], "validation": [], "test": [0]}', encoding="utf-8")

    with pytest.raises(StaleFitRecordError) as stale:
        _evaluation_inputs_of_first_assignment(
            two_assignment_case_config, neuralls_settings, trained_models
        )

    assert (stale.value.reason, stale.value.assignment) == (StaleFitReason.OTHER_SPLIT, "assign-ok")


def test_to_eval_run_spec_builds_run_spec_from_prepared_evaluation(
    tmp_path: Path,
    training_presentation: TrainingPresentation,
    eval_inputs: EvaluationInputs,
) -> None:
    """to_eval_run_spec() carries each child's own resolved settings into the sweep."""
    settings_sentinel = object()
    prepared = PreparedEvaluation(
        inference_settings=settings_sentinel,
        assignment=AssignmentEntry(id="assign-ok", dataset="d1", job="j1"),
        presentation=training_presentation,
        inputs=eval_inputs,
        output_root=tmp_path,
    )

    run_spec = to_eval_run_spec(prepared)

    assert run_spec.id == "assign-ok"
    assert run_spec.label == "POD | CG Errors (k=20, N=100)"
    assert run_spec.settings is settings_sentinel
    assert run_spec.run_name == "POD | CG Errors (k=20, N=100)"


def test_finalize_eval_child_saves_outputs_and_tags_run(
    tmp_path: Path,
    training_presentation: TrainingPresentation,
    eval_inputs: EvaluationInputs,
) -> None:
    """_finalize_eval_child saves metrics/figures and tags the child's MLflow run."""
    mock_client = MagicMock()
    prepared = _fake_prepared_evaluation(tmp_path, "assign-ok", training_presentation, eval_inputs)
    fake_result = SimpleNamespace(mlflow_run_id="eval-1", metrics={"mae": 0.1}, figures={})

    result = _finalize_eval_child(prepared, fake_result, mock_client)

    assert result.assignment_id == "assign-ok"
    assert result.evaluation_run_id == "eval-1"
    assert result.metrics == {"mae": 0.1}
    metrics_file = tmp_path / "eval" / "assign-ok" / "metrics" / "evaluation_metrics.json"
    assert metrics_file.exists()
    assert mock_client.set_tag.called


def test_eval_report_labels_bars_and_label_map_by_training_presentation(
    tmp_path: Path, training_presentation_of: Callable[[str], TrainingPresentation]
) -> None:
    results = [
        EvaluationRunResult(
            assignment_id="a-17",
            presentation=training_presentation_of("Alpha"),
            evaluation_run_id="eval-1",
            metrics={"mae": 0.2},
            checkpoint=tmp_path / "model.ckpt",
            split_file=tmp_path / "split.json",
            figures_dir=tmp_path / "figures",
        )
    ]
    batch = EvaluationBatchResult(
        results=results,
        failed=(),
        label_map=_make_label_map(results),
        output_dir=tmp_path,
        tracking_store=FAKE_STORE,
        parent_run_id="parent-run-1",
    )

    with (
        patch(
            "neuralls.composition.assignments.evaluation_metric_report.plot_method_bars"
        ) as plot_fn,
        patch(
            "neuralls.composition.assignments.evaluation_metric_report.log_batch_artifacts_to_mlflow"
        ),
    ):
        write_eval_metric_report(batch, metric="mae")

    expected = render_training_label(results[0].presentation)
    assert expected == "Alpha | CG Errors (k=20, N=100)"
    assert plot_fn.call_args.args[0].label("a-17") == expected
    assert batch.label_map["a-17"]["assignment_label"] == expected
