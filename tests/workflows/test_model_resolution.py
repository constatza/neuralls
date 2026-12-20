"""Strict model_ref resolution helpers and an assignment's training-run lookup."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import MlflowException

from neuralls.composition.assignments import model_resolution
from neuralls.composition.assignments.model_resolution import (
    AssignmentModelContext,
    ModelResolution,
    TrainingLookup,
    resolve_model_ref,
    resolve_preconditioner_models,
    resolve_preconditioner_models_with_warnings,
)
from neuralls.domain.identity import Reused, StageIdentity
from neuralls.platform.config.models.checkpoint_refs import (
    ByAlias,
    ByRunId,
    LoggedModelRefConfig,
    RegisteredModelRefConfig,
    TrainedAssignmentRefConfig,
)
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.tracking.artifact_access import (
    ArtifactLeaseManager,
    NoopArtifactLeaseManager,
)
from neuralls.platform.tracking.model_registry import (
    CHECKPOINT_ARTIFACT_PATH_TAG,
)
from neuralls.platform.tracking.services import MlflowTrackingServices
from neuralls.shared.digest import canonical_digest
from tests.fakes.checkpoint_lease_manager import CheckpointLeaseManager

# Never opened: every test patches the MLflow-facing collaborators.
TRACKING_URI = "sqlite:///workspace/mlflow.db"
WORKSPACE = Path("workspace")


@pytest.fixture
def noop_artifact_leases() -> ArtifactLeaseManager:
    """Lease manager for tests that must not resolve MLflow artifacts."""
    return NoopArtifactLeaseManager()


def test_resolve_preconditioner_models_keeps_non_neural_specs(
    noop_artifact_leases: ArtifactLeaseManager,
) -> None:
    """Non-neural preconditioners pass through unchanged."""
    jacobi = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    resolved = resolve_preconditioner_models(
        specs=[jacobi],
        tracking_uri=TRACKING_URI,
        artifact_leases=noop_artifact_leases,
    )
    assert resolved == [jacobi]


@patch("neuralls.composition.assignments.model_resolution.resolve_model_ref")
def test_resolve_preconditioner_models_sets_resolved_checkpoint(
    mock_resolve_model_ref,
    noop_artifact_leases: ArtifactLeaseManager,
) -> None:
    """Neural specs receive resolved_checkpoint_path from resolver."""
    checkpoint = WORKSPACE / "resolved.ckpt"
    mock_resolve_model_ref.return_value = ModelResolution(
        model_uri="runs:/run-1/model",
        run_id="run-1",
        checkpoint_path=checkpoint,
    )

    neural = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        model_ref=LoggedModelRefConfig(selector=ByRunId(run_id="run-1")),
    )

    resolved = resolve_preconditioner_models(
        specs=[neural],
        tracking_uri=TRACKING_URI,
        artifact_leases=noop_artifact_leases,
    )
    assert len(resolved) == 1
    resolved_neural = resolved[0]
    assert isinstance(resolved_neural, NeuralPreconditionerConfig)
    assert resolved_neural.type == PreconditionerType.NEURAL
    assert resolved_neural.checkpoint_path == checkpoint
    assert resolved_neural.resolved_checkpoint_path == checkpoint


@patch("neuralls.composition.assignments.model_resolution.resolve_model_ref")
def test_resolve_preconditioner_models_keeps_explicit_checkpoint(
    mock_resolve_model_ref,
    noop_artifact_leases: ArtifactLeaseManager,
) -> None:
    """Neural specs with explicit checkpoint_path bypass model_ref resolution."""
    checkpoint = WORKSPACE / "explicit.ckpt"
    neural = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        checkpoint_path=checkpoint,
    )

    resolved = resolve_preconditioner_models(
        specs=[neural],
        tracking_uri=TRACKING_URI,
        artifact_leases=noop_artifact_leases,
    )

    mock_resolve_model_ref.assert_not_called()
    assert len(resolved) == 1
    resolved_neural = resolved[0]
    assert isinstance(resolved_neural, NeuralPreconditionerConfig)
    assert resolved_neural.checkpoint_path == checkpoint
    assert resolved_neural.resolved_checkpoint_path == checkpoint


def test_resolve_preconditioner_models_requires_model_source(
    noop_artifact_leases: ArtifactLeaseManager,
) -> None:
    """Neural specs without checkpoint_path/model_ref are invalid for resolution."""
    neural = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
    )

    with pytest.raises(ValueError):
        resolve_preconditioner_models(
            specs=[neural],
            tracking_uri=TRACKING_URI,
            artifact_leases=noop_artifact_leases,
        )


def test_resolve_model_ref_dataset_placeholder_requires_dataset_alias(
    noop_artifact_leases: ArtifactLeaseManager,
) -> None:
    """Using alias=@dataset requires a provided dataset alias context."""
    neural = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        model_ref=RegisteredModelRefConfig(
            name="NormScaledLinearFFNN",
            selector=ByAlias(alias="@dataset"),
        ),
    )
    with pytest.raises(ValueError):
        resolve_model_ref(
            spec=neural,
            tracking_uri=TRACKING_URI,
            artifact_leases=noop_artifact_leases,
            tracking=MlflowTrackingServices(client_factory=MagicMock()),
        )


def test_resolve_model_ref_rejects_mismatched_artifact_lease_store() -> None:
    """Model metadata and artifact leases must come from the same tracking store."""

    class MismatchedLeaseManager(NoopArtifactLeaseManager):
        @property
        def tracking_uri(self) -> str | None:
            return "sqlite:////tmp/other-mlflow.db"

    neural = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        model_ref=LoggedModelRefConfig(selector=ByRunId(run_id="run-1")),
    )

    with pytest.raises(ValueError):
        resolve_model_ref(
            spec=neural,
            tracking_uri=TRACKING_URI,
            artifact_leases=MismatchedLeaseManager(),
        )


def test_resolve_model_ref_normalizes_explicit_at_alias() -> None:
    """Registered alias values strip @ prefix before MLflow lookup."""
    client = MagicMock()
    version = client.get_model_version_by_alias.return_value
    version.run_id = "run-1"
    version.version = "1"
    version.tags = {CHECKPOINT_ARTIFACT_PATH_TAG: "checkpoints/best.ckpt"}
    artifact_leases = CheckpointLeaseManager(checkpoint_root=WORKSPACE)

    neural = NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        model_ref=RegisteredModelRefConfig(
            name="NormScaledLinearFFNN",
            selector=ByAlias(alias="@solutions"),
        ),
    )
    resolve_model_ref(
        spec=neural,
        tracking_uri=TRACKING_URI,
        artifact_leases=artifact_leases,
        tracking=MlflowTrackingServices(client_factory=MagicMock(return_value=client)),
    )

    client.get_model_version_by_alias.assert_called_once_with(
        "NormScaledLinearFFNN",
        "solutions",
    )
    assert artifact_leases.file_calls == [("run-1", "checkpoints/best.ckpt")]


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
