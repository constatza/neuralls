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
from dlkit.common import ChildSuccess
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
    EvaluationAssignmentContext,
    EvaluationConfigPaths,
    PreparedEvaluation,
    _as_inference_job,
    _materialize_inference_settings,
    _with_eval_runtime_dataset,
    prepare_evaluation_settings,
    to_eval_run_spec,
)
from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.dataset_entries import entry_from_path
from neuralls.platform.config.loaders import load_case_config
from neuralls.platform.config.models.experiments import AssignmentEntry
from neuralls.platform.config.resolution import build_sqlite_tracking_uri
from neuralls.platform.tracking.artifact_access import NoopArtifactLeaseManager
from neuralls.platform.tracking.evaluation_artifacts import (
    TrainingConfigArtifacts,
    TrainingEvaluationArtifacts,
)
from neuralls.platform.tracking.run_names import render_training_label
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


SPLIT_ARTIFACT_PATH = "splits/split.json"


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
                training_run_id="train-1",
                evaluation_run_id="eval-1",
                metrics={"mae": 0.2, "eval/rmse": 0.4},
                split_file=tmp_path / "split.json",
                split_artifact_path=SPLIT_ARTIFACT_PATH,
                figures_dir=tmp_path / "figures",
            )
        ],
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


def test_materialize_inference_settings_uses_staged_config_paths(
    monkeypatch,
    tmp_path: Path,
    minimal_training_job: TrainingJobConfig,
) -> None:
    job = minimal_training_job
    staged_job = tmp_path / "staged-job.toml"
    staged_data = tmp_path / "staged-data.toml"
    current_job = tmp_path / "current-job.toml"
    current_data = tmp_path / "current-data.toml"
    split_file = tmp_path / "split.json"
    checkpoint = tmp_path / "model.ckpt"
    _write_split(split_file)
    checkpoint.write_bytes(b"checkpoint")
    for path in (staged_job, staged_data, current_job, current_data):
        path.write_text("", encoding="utf-8")
    load_assignment = MagicMock(
        return_value=SimpleNamespace(workspace=SimpleNamespace(data_dir=tmp_path))
    )
    monkeypatch.setattr(
        "neuralls.composition.assignments.evaluation_prepare.load_assignment",
        load_assignment,
    )
    monkeypatch.setattr(
        "neuralls.composition.assignments.evaluation_prepare.load_dlkit_job",
        lambda path, settings: job,
    )
    np.save(tmp_path / "rhs.npy", np.zeros((4, 3)))
    np.save(tmp_path / "solutions.npy", np.ones((4, 3)))
    contract = default_training_dataset_contract()
    features = [
        entry_from_path(
            tmp_path / "rhs.npy",
            name=contract.primary_input_name,
            model_input=True,
            role="feature",
        )
    ]
    targets = [
        entry_from_path(
            tmp_path / "solutions.npy",
            name=contract.target_name,
            model_input=False,
            role="target",
        )
    ]
    monkeypatch.setattr(
        "neuralls.composition.assignments.evaluation_prepare._load_and_prepare_data",
        lambda settings, workspace, contract: (
            SimpleNamespace(rhs_source=SimpleNamespace(path=Path("rhs.npy"))),
            features,
            targets,
        ),
    )
    context = EvaluationAssignmentContext(
        client=MagicMock(),
        training_run_id="train-1",
        artifacts=TrainingEvaluationArtifacts(
            checkpoint_path=checkpoint,
            split_file=split_file,
            split_artifact_path=SPLIT_ARTIFACT_PATH,
            config_artifacts=TrainingConfigArtifacts(config_dir=None),
        ),
        config_paths=EvaluationConfigPaths(
            job_config_path=current_job,
            data_config_path=current_data,
            staged_job_config_path=staged_job,
            staged_data_config_path=staged_data,
        ),
    )

    _materialize_inference_settings(
        experiment_name="case/config",
        settings=MagicMock(),
        assignment=AssignmentEntry(id="a1", dataset="d1", job="j1"),
        output_root=tmp_path,
        case_config_path=tmp_path / "case.toml",
        context=context,
    )

    assert load_assignment.call_args.kwargs["job_config_path"] == staged_job
    assert load_assignment.call_args.kwargs["data_config_path"] == staged_data


def test_eval_child_settings_track_to_the_session_store(
    minimal_training_job: TrainingJobConfig, training_presentation: TrainingPresentation
) -> None:
    """Each eval child's dlkit settings name the session's store: dlkit reads no other."""
    context = SimpleNamespace(
        training_run_id="train-1",
        client=MagicMock(),
        artifacts=SimpleNamespace(
            split_file=Path("split.json"), split_artifact_path=SPLIT_ARTIFACT_PATH
        ),
    )
    with (
        patch(
            "neuralls.composition.assignments.evaluation_prepare._build_eval_context",
            return_value=context,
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
            case_config_path=Path("case.toml"),
            experiment_name="case/config",
            tracking_store=FAKE_STORE,
            artifact_leases=NoopArtifactLeaseManager(),
            tracking=MagicMock(),
        )

    tracking = prepared.inference_settings.tracking
    assert (tracking.backend, tracking.uri) == ("mlflow", FAKE_STORE.uri)


@pytest.fixture
def two_assignment_case_config(tmp_path: Path) -> Path:
    """Case config TOML with two eval assignments and a POD one eval leaves out."""
    path = tmp_path / "case.toml"
    path.write_text(
        "\n".join(
            [
                "[mlflow]",
                f'tracking_uri = "{build_sqlite_tracking_uri(tmp_path / "mlruns" / "mlflow.db")}"',
                "",
                "[[jobs]]",
                'id = "ffnn"',
                'path = "jobs/ffnn.toml"',
                "",
                "[[jobs]]",
                'id = "pod"',
                'path = "jobs/pod.toml"',
                "",
                "[[datasets]]",
                'id = "test-solutions"',
                'path = "datasets/test-solutions.toml"',
                "",
                "[[assignments]]",
                'id = "assign-ok"',
                'job = "ffnn"',
                'dataset = "test-solutions"',
                "",
                "[[assignments]]",
                'id = "assign-fail"',
                'job = "ffnn"',
                'dataset = "test-solutions"',
                "",
                "[[assignments]]",
                'id = "assign-pod"',
                'job = "pod"',
                'dataset = "test-solutions"',
                "",
            ]
        ),
        encoding="utf-8",
    )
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
    tmp_path: Path, assignment_id: str, presentation: TrainingPresentation
) -> PreparedEvaluation:
    """Minimal ``PreparedEvaluation`` stand-in for these integration tests.

    Mirrors ``tests/integration/test_training_sweep.py``'s ``_fake_prepared_training``: a real
    ``PreparedEvaluation`` (needed so ``_finalize_eval_child`` can read its
    fields) with a duck-typed ``AssignmentEntry`` and a mocked MLflow client —
    the real settings-resolution pipeline is skipped by mocking
    ``prepare_evaluation_settings``/``run_multirun_spec``.
    """
    return PreparedEvaluation(
        inference_settings=MagicMock(),
        assignment=AssignmentEntry(id=assignment_id, dataset="d1", job="j1"),
        presentation=presentation,
        training_run_id="train-1",
        client=MagicMock(),
        split_file=tmp_path / "split.json",
        split_artifact_path=SPLIT_ARTIFACT_PATH,
        output_root=tmp_path,
    )


def test_eval_batch_continues_after_one_assignment_fails(
    two_assignment_case_config: Path,
    tmp_path: Path,
    neuralls_settings,
    training_presentation: TrainingPresentation,
) -> None:
    """One failing assignment must not discard the rest of the batch's results.

    Mirrors run_assignment_sweep's resilience (training_batch.py): a per-assignment
    failure is logged and skipped, not allowed to abort the whole batch and
    lose already-completed reporting.
    """
    cfg = load_case_config(two_assignment_case_config, neuralls_settings)
    prepared_ok = _fake_prepared_evaluation(tmp_path, "assign-ok", training_presentation)
    fake_result = SimpleNamespace(mlflow_run_id="eval-1", metrics={"mae": 0.1}, figures={})
    sweep_result = SimpleNamespace(
        parent_run_id="parent-run-1",
        children=(
            ChildSuccess(
                child_id="assign-ok", label="assign-ok", run_id="eval-1", result=fake_result
            ),
        ),
    )

    def _fake_prepare(*, assignment, **kwargs):
        if assignment.id == "assign-fail":
            raise RuntimeError("checkpoint missing")
        return prepared_ok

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
        ) as mock_prepare,
        patch(
            "neuralls.composition.assignments.evaluation.run_multirun_spec",
            return_value=sweep_result,
        ) as mock_sweep,
        patch("neuralls.composition.assignments.evaluation.finalize_session_parent_run"),
    ):
        batch = eval_batch(
            cfg=cfg,
            settings=neuralls_settings,
            case_config_path=CaseConfigPath.resolve(two_assignment_case_config),
        )

    assert [call.kwargs["assignment"].id for call in mock_prepare.call_args_list] == [
        "assign-ok",
        "assign-fail",
    ]
    assert mock_sweep.called
    assert [result.assignment_id for result in batch.results] == ["assign-ok"]


def test_eval_batch_falls_back_to_own_parent_run_when_every_assignment_fails(
    two_assignment_case_config: Path,
    neuralls_settings,
    training_presentation: TrainingPresentation,
) -> None:
    """No RunSpecs to dispatch still needs one MLflow run for the summary report.

    dlkit rejects an empty sweep, so when every assignment fails in phase 1,
    eval_batch must fall back to creating its own session-parent run rather
    than calling run_multirun_spec at all.
    """
    cfg = load_case_config(two_assignment_case_config, neuralls_settings)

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
            side_effect=RuntimeError("checkpoint missing"),
        ),
        patch("neuralls.composition.assignments.evaluation.run_multirun_spec") as mock_sweep,
        patch(
            "neuralls.composition.assignments.evaluation.create_session_parent_run",
            return_value="fallback-parent-run",
        ) as mock_create,
        patch(
            "neuralls.composition.assignments.evaluation.finalize_session_parent_run"
        ) as mock_finalize,
    ):
        batch = eval_batch(
            cfg=cfg,
            settings=neuralls_settings,
            case_config_path=CaseConfigPath.resolve(two_assignment_case_config),
        )

    assert not mock_sweep.called
    assert mock_create.called
    assert batch.results == []
    assert batch.parent_run_id == "fallback-parent-run"
    assert mock_finalize.call_args.kwargs["status"] == "FAILED"


def test_to_eval_run_spec_builds_run_spec_from_prepared_evaluation(
    tmp_path: Path,
    training_presentation: TrainingPresentation,
) -> None:
    """to_eval_run_spec() carries each child's own resolved settings into the sweep."""
    settings_sentinel = object()
    prepared = PreparedEvaluation(
        inference_settings=settings_sentinel,
        assignment=AssignmentEntry(id="assign-ok", dataset="d1", job="j1"),
        presentation=training_presentation,
        training_run_id="train-1",
        client=MagicMock(),
        split_file=tmp_path / "split.json",
        split_artifact_path=SPLIT_ARTIFACT_PATH,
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
) -> None:
    """_finalize_eval_child saves metrics/figures and tags the child's MLflow run."""
    mock_client = MagicMock()
    prepared = _fake_prepared_evaluation(tmp_path, "assign-ok", training_presentation)
    prepared = replace(prepared, client=mock_client)
    fake_result = SimpleNamespace(mlflow_run_id="eval-1", metrics={"mae": 0.1}, figures={})

    result = _finalize_eval_child(prepared, fake_result)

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
            training_run_id="train-1",
            evaluation_run_id="eval-1",
            metrics={"mae": 0.2},
            split_file=tmp_path / "split.json",
            split_artifact_path=SPLIT_ARTIFACT_PATH,
            figures_dir=tmp_path / "figures",
        )
    ]
    batch = EvaluationBatchResult(
        results=results,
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
