"""The training run's MLflow naming, the tracking run it reports, and its local checkpoint."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

from dlkit.common.results import TrainingResult as DlkitTrainingResult

from neuralls.composition.assignments.assembler import AssignmentIdentity
from neuralls.composition.tracking.run_specs import build_training_run_spec, training_run_name
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.domain.solver.models.cost import FitTracking, TrackedRun, Untracked
from neuralls.platform.config.tracking_store import (
    ServerStore,
    SqliteStore,
    TrackingStore,
    TrackingUriError,
    parse_tracking_store,
)
from neuralls.platform.storage.checkpoints import get_latest_checkpoint
from neuralls.platform.tracking.mlflow import MlflowRunConfig

BEST_CHECKPOINT_ARTIFACT_KEY: Final = "best_checkpoint"
LAST_CHECKPOINT_ARTIFACT_KEY: Final = "last_checkpoint"
RETAINED_CHECKPOINTS_DIR_NAME: Final = "retained-checkpoints"
REPORTED_TRACKING_URI_METRIC: Final = "mlflow_tracking_uri"
"""Key of the tracking URI dlkit reports in a training result's ``metrics``."""
REPORTED_RUN_ID_METRIC: Final = "mlflow_run_id"
"""Key of the run id dlkit reports in a training result's ``metrics`` when it tracked one."""


class TrackingStoreMismatchError(RuntimeError):
    """dlkit reports tracking a run to a store other than the session's.

    The session patched its store into the job's settings, so a different reported URI means
    the run landed where the fit record would not point.

    Attributes:
        reported_uri: The URI dlkit reported.
        session_uri: The URI of the session's store.
    """

    def __init__(self, reported_uri: str, session_uri: str) -> None:
        super().__init__(
            f"dlkit tracked the run to {reported_uri!r}, not to the session store {session_uri!r}."
        )
        self.reported_uri = reported_uri
        self.session_uri = session_uri


class MissingCheckpointError(RuntimeError):
    """A training job that finished without leaving a checkpoint on disk.

    Attributes:
        checkpoint_dir: The job's checkpoint directory, which holds none.
    """

    def __init__(self, checkpoint_dir: Path) -> None:
        super().__init__(f"Training left no checkpoint in '{checkpoint_dir}'.")
        self.checkpoint_dir = checkpoint_dir


def _build_training_run_config(
    *,
    identity: AssignmentIdentity,
    presentation: TrainingPresentation,
    experiment_name: str,
    workspace_root: Path,
) -> MlflowRunConfig:
    """Build the MLflow run config of a training run, the one child of its session's sweep.

    The run is named without a timestamp: its session parent run carries one.

    Args:
        identity: Resolved assignment identity. A run is tagged with the
            structured training tags only when its assignment, dataset, and job
            registry ids are all present; otherwise it falls back to a bare,
            untagged run.
        presentation: What the run trains and the notation its name is rendered with.
        experiment_name: The case config's MLflow experiment.
        workspace_root: Root directory for the training workspace.
    """
    if identity.assignment_id and identity.dataset_registry_id and identity.job_registry_id:
        return build_training_run_spec(
            assignment_id=identity.assignment_id,
            dataset_id=identity.dataset_registry_id,
            job_id=identity.job_registry_id,
            presentation=presentation,
            experiment_name=experiment_name,
            workspace_root=workspace_root,
            include_timestamp=False,
        )
    return MlflowRunConfig(
        experiment_name=experiment_name,
        name=training_run_name(presentation, include_timestamp=False),
        tags={},
        workspace_root=workspace_root,
    )


def _names_store(uri: object, store: TrackingStore) -> bool:
    """Whether *uri* names *store*.

    Two servers are one store when their URLs are equal. dlkit reports a sqlite database
    after ``Path.resolve()``, so two sqlite paths are one store when they resolve to the
    same file: a session under a symlinked output root is not a mismatch. A server and a
    sqlite database are never one store.
    """
    if not isinstance(uri, str):
        return False
    try:
        reported = parse_tracking_store(uri)
    except TrackingUriError:
        return False
    match reported, store:
        case ServerStore(url=reported_url), ServerStore(url=session_url):
            return reported_url == session_url
        case SqliteStore(db=reported_db), SqliteStore(db=session_db):
            return reported_db.resolve() == session_db.resolve()
        case (ServerStore(), SqliteStore()) | (SqliteStore(), ServerStore()):
            return False


def fit_tracking(training_result: DlkitTrainingResult, store: TrackingStore) -> FitTracking:
    """The tracking run a training result reports: a run in ``store``, else none.

    The session patched ``store`` into the job's settings, so the run dlkit reports lives
    there; a tracking URI it reports must name that same store.

    Raises:
        TrackingStoreMismatchError: dlkit reports a tracking URI of another store.
    """
    metrics = training_result.metrics
    reported_uri = metrics.get(REPORTED_TRACKING_URI_METRIC)
    if reported_uri is not None and not _names_store(reported_uri, store):
        raise TrackingStoreMismatchError(str(reported_uri), store.uri)
    match metrics.get(REPORTED_RUN_ID_METRIC):
        case str() as run_id if run_id:
            return TrackedRun(store.uri, run_id)
        case _:
            return Untracked()


def _iter_local_checkpoint_candidates(
    training_result: Any,
    workspace: Any,
) -> Iterator[Path | str | None]:
    """Yield local checkpoint candidates in descending order of authority.

    Lazily evaluated: the workspace directory scans only run once every
    result-supplied candidate ahead of them has been rejected.

    Args:
        training_result: DLKit training result object.
        workspace: Assignment workspace (provides checkpoint_dir, root_dir).

    Yields:
        Each candidate location, which may be unset or may not exist on disk.
    """
    yield getattr(training_result, "checkpoint_path", None)

    artifacts = getattr(training_result, "artifacts", {}) or {}
    for key in (BEST_CHECKPOINT_ARTIFACT_KEY, LAST_CHECKPOINT_ARTIFACT_KEY):
        yield artifacts.get(key)

    yield get_latest_checkpoint(workspace.checkpoint_dir)
    yield get_latest_checkpoint(workspace.root_dir / RETAINED_CHECKPOINTS_DIR_NAME)


def _resolve_local_training_checkpoint(
    *,
    training_result: Any,
    workspace: Any,
) -> Path | None:
    """Resolve the produced checkpoint from local artifacts only.

    Args:
        training_result: DLKit training result object.
        workspace: Assignment workspace (provides checkpoint_dir, root_dir).

    Returns:
        The first candidate from `_iter_local_checkpoint_candidates` that
        exists on disk, or None when no local checkpoint exists.
    """
    for candidate in _iter_local_checkpoint_candidates(training_result, workspace):
        if candidate is None:
            continue
        checkpoint = Path(candidate)
        if checkpoint.exists():
            return checkpoint
    return None
