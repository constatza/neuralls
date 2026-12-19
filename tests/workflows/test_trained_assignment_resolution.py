"""Strict, unambiguous resolution of an assignment's training run."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import MlflowException

from neuralls.composition.assignments import model_resolution
from neuralls.composition.assignments.model_resolution import (
    AssignmentModelContext,
    TrainingLookup,
    resolve_model_ref,
    resolve_preconditioner_models_with_warnings,
)
from neuralls.domain.identity import Reused, StageIdentity
from neuralls.platform.config.models.checkpoint_refs import TrainedAssignmentRefConfig
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    PreconditionerType,
)
from neuralls.platform.tracking.artifact_access import NoopArtifactLeaseManager
from neuralls.shared.digest import canonical_digest

ASSIGNMENT_ID = "pod_rank10"


@pytest.fixture
def ref() -> TrainedAssignmentRefConfig:
    """Strict ref to the assignment under test."""
    return TrainedAssignmentRefConfig(assignment_id=ASSIGNMENT_ID)


@pytest.fixture
def identity() -> StageIdentity:
    """The assignment's current derived training identity."""
    return StageIdentity.build("training", {"dataset": canonical_digest("d")})


@pytest.fixture
def lookup(identity: StageIdentity) -> TrainingLookup:
    """Training experiment plus the current training identity."""
    return TrainingLookup(experiment_name="Train-Case", identity=identity)


@pytest.fixture
def tracking() -> MagicMock:
    """Tracking services whose identity store is a mock the strict resolver asks."""
    return MagicMock()


@pytest.fixture
def checkpoint() -> Path:
    """A checkpoint path standing in for the leased artifact (never opened)."""
    return Path("model.ckpt")


@pytest.fixture
def neural_spec(ref: TrainedAssignmentRefConfig) -> NeuralPreconditionerConfig:
    """Neural preconditioner stub referencing the assignment's training run."""
    return NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL, assignment=ASSIGNMENT_ID, model_ref=ref
    )


@pytest.fixture
def path_spec() -> NeuralPreconditionerConfig:
    """Neural preconditioner with a direct checkpoint path, resolved without tracking."""
    return NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL, checkpoint_path=Path("kept.ckpt")
    )


def _resolve(ref: TrainedAssignmentRefConfig, lookup: TrainingLookup | None, tracking: MagicMock):
    return resolve_model_ref(
        spec=NeuralPreconditionerConfig(
            type=PreconditionerType.NEURAL, assignment=ASSIGNMENT_ID, model_ref=ref
        ),
        tracking_uri="sqlite:///unused",
        artifact_leases=NoopArtifactLeaseManager(),
        training=lookup,
        tracking=tracking,
    )


def test_lookup_is_scoped_to_experiment_and_exact_identity(
    ref: TrainedAssignmentRefConfig,
    lookup: TrainingLookup,
    identity: StageIdentity,
    checkpoint: Path,
    tracking,
) -> None:
    """The store is built for the training experiment, requires a checkpoint, and is
    asked for exactly the assignment's identity."""
    tracking.identity_store.return_value.find.return_value = Reused(run_id="run-1")
    with patch.object(model_resolution, "_resolve_checkpoint_for_run", return_value=checkpoint):
        resolution = _resolve(ref, lookup, tracking)

    tracking.identity_store.assert_called_once_with(
        tracking_uri="sqlite:///unused",
        experiment="Train-Case",
        require_checkpoint=True,
    )
    tracking.identity_store.return_value.find.assert_called_once_with(identity)
    assert (resolution.run_id, resolution.checkpoint_path) == ("run-1", checkpoint)


def test_no_matching_run_is_an_error_not_a_fallback(
    ref: TrainedAssignmentRefConfig, lookup: TrainingLookup, tracking
) -> None:
    """When nothing matches the current inputs, resolution raises with guidance."""
    tracking.identity_store.return_value.find.return_value = None
    with pytest.raises(ValueError):
        _resolve(ref, lookup, tracking)


def test_missing_identity_fails_without_searching(
    ref: TrainedAssignmentRefConfig, tracking
) -> None:
    """An ungenerated dataset cannot be verified, so no search is attempted."""
    with pytest.raises(ValueError):
        _resolve(ref, TrainingLookup(experiment_name="Train-Case", identity=None), tracking)
    tracking.identity_store.assert_not_called()


def test_missing_training_context_is_an_error(
    ref: TrainedAssignmentRefConfig, tracking: MagicMock
) -> None:
    """A ref resolved without any assignment context raises instead of guessing."""
    with pytest.raises(ValueError):
        _resolve(ref, None, tracking)


def test_tracking_errors_skip_one_model_instead_of_aborting(
    neural_spec: NeuralPreconditionerConfig,
    path_spec: NeuralPreconditionerConfig,
    lookup: TrainingLookup,
    tracking: MagicMock,
) -> None:
    """A transport MLflow failure for one model is one warning; the next model still resolves."""
    tracking.identity_store.return_value.find.side_effect = MlflowException("server down")
    result = resolve_preconditioner_models_with_warnings(
        specs=[neural_spec, path_spec],
        tracking_uri="sqlite:///unused",
        artifact_leases=NoopArtifactLeaseManager(),
        assignment_contexts={ASSIGNMENT_ID: AssignmentModelContext(training=lookup)},
        skip_unresolved=True,
        tracking=tracking,
    )

    assert [spec.name for spec in result.specs] == [path_spec.name]
    assert result.warnings == (f"Skipping {neural_spec.name}: server down",)
