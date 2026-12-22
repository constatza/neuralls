"""Tests for one assignment's training settings and its dlkit result unwrapping."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from dlkit.common.results import TrainingResult

from neuralls.composition.assignments.assembler import AssignmentIdentity
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.workspace import AssignmentWorkspace
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import ServerStore
from neuralls.platform.tracking.run_names import run_name_text

TRACKING_STORE = ServerStore(url="http://tracking.test:5000")
"""The session's store; no test contacts it."""


@dataclass(frozen=True, slots=True)
class ScratchDir:
    """The temp directory ``prepare_training_settings`` is handed, and the removal it gets."""

    path: Path
    rmtree: MagicMock


@pytest.fixture
def scratch_dir() -> Iterator[ScratchDir]:
    """Stand in for the temp directory ``prepare_training_settings`` creates and removes.

    Only the training module's own ``tempfile`` and ``shutil`` names are replaced, so no
    other caller in the process loses ``mkdtemp`` or ``rmtree``; every collaborator that
    would use the directory is patched, so nothing touches disk.
    """
    scratch = Path("scratch/neuralls_train")
    with (
        patch("neuralls.composition.assignments.training.tempfile") as tempfile_module,
        patch("neuralls.composition.assignments.training.shutil") as shutil_module,
    ):
        tempfile_module.mkdtemp.return_value = str(scratch)
        yield ScratchDir(scratch, shutil_module.rmtree)


@pytest.mark.parametrize(
    ("identity", "job_id", "expected_tags"),
    [
        (
            AssignmentIdentity(
                assignment_id="exp-1", dataset_registry_id="dataset-1", job_registry_id="job-1"
            ),
            "job-1",
            {
                "phase": "training",
                "assignment_id": "exp-1",
                "dataset_id": "dataset-1",
                "dataset": "Test problem | CG Errors (k=20, N=100)",
                "job_id": "job-1",
                "assignment_label": "POD | CG Errors (k=20, N=100)",
            },
        ),
        (
            AssignmentIdentity(assignment_id="legacy-exp", dataset_registry_id="dataset-legacy"),
            None,
            {},
        ),
    ],
    ids=["registry-ids-tag-the-run", "no-registry-ids-untagged"],
)
def test_prepare_training_settings_builds_explicit_mlflow_run_config(
    identity: AssignmentIdentity,
    job_id: str | None,
    expected_tags: dict[str, str],
    scratch_dir: ScratchDir,
    training_presentation: TrainingPresentation,
    neuralls_settings: NeurallsSettings,
) -> None:
    """Preparation builds explicit experiment/run names; registry ids add structured tags.

    Targets ``prepare_training_settings()`` directly: both batch orchestrators call
    ``prepare_training_settings()``/``finalize_prepared_training()`` directly, so only
    the settings-building half needs exercising here; no execute()/finalize mocks are
    needed since this function never calls either.
    """
    from neuralls.composition.assignments.training import (
        cleanup_prepared_training,
        prepare_training_settings,
    )

    config_path = Path("configs/model.toml")
    data_config_path = Path("configs/data.toml")

    workspace = AssignmentWorkspace(
        dataset_id=identity.dataset_registry_id,
        run_id="workspace-run",
        root_dir=scratch_dir.path / "workspace",
        data_dir=scratch_dir.path / "workspace" / "data",
    )

    experiment = SimpleNamespace(
        settings=SimpleNamespace(data=None),
        workspace=workspace,
        spec=SimpleNamespace(
            assignment_id=identity.assignment_id,
            dataset_id=identity.dataset_registry_id,
            job_id=job_id,
        ),
    )

    with (
        patch(
            "neuralls.composition.assignments.training.load_assignment", return_value=experiment
        ) as mock_load,
        patch(
            "neuralls.composition.assignments.training._load_and_prepare_data",
            return_value=(
                SimpleNamespace(rhs_source=SimpleNamespace(path=Path("rhs.npy"))),
                [],
                [],
            ),
        ),
        patch(
            "neuralls.composition.assignments.training._configure_training_pipeline",
            return_value=(experiment.settings, workspace),
        ),
        patch(
            "neuralls.composition.assignments.training.patch_model",
            side_effect=lambda s, _: s,
        ) as mock_patch_model,
        patch(
            "neuralls.composition.assignments.training.load_tracking_config",
            return_value=None,
        ),
    ):
        prepared = prepare_training_settings(
            settings=neuralls_settings,
            config_path=config_path,
            data_source=DatasetFile(data_config_path),
            identity=identity,
            presentation=training_presentation,
            experiment_name="CustomTrain",
            tracking_store=TRACKING_STORE,
            tracking_config=Path("configs/tracking.toml"),
        )
    cleanup_prepared_training(prepared)
    scratch_dir.rmtree.assert_called_once_with(scratch_dir.path, ignore_errors=True)

    load_kwargs = mock_load.call_args.kwargs
    assert load_kwargs["job_config_path"] == config_path
    assert load_kwargs["data_source"] == DatasetFile(data_config_path)

    run_config = prepared.run_config
    assert run_config.experiment_name == "CustomTrain"
    # The one child of its session's sweep: the session parent run carries the timestamp.
    assert run_name_text(run_config.name) == "POD | CG Errors (k=20, N=100)"
    assert run_config.tags == expected_tags
    # The job's dlkit settings track to the session's store, not to one of their own.
    assert mock_patch_model.call_args.args[1] == {
        "tracking": {"backend": "mlflow", "uri": TRACKING_STORE.uri}
    }


def test_execute_result_unwraps_optimization_result() -> None:
    """Optimization results are normalized to their nested training result."""
    from dlkit.common.results import OptimizationResult, TrialRecord

    from neuralls.composition.assignments.training import _unwrap_execution_result

    training_result = TrainingResult(
        model_state=None,
        metrics={"val/loss": 0.1},
        artifacts={},
        duration_seconds=1.0,
    )
    optimization_result = OptimizationResult(
        best_trial=TrialRecord(number=1, value=0.1, params={}, state="COMPLETE"),
        training_result=training_result,
        study_summary={},
        duration_seconds=2.0,
    )

    assert _unwrap_execution_result(training_result) is training_result
    assert _unwrap_execution_result(optimization_result) is training_result
