"""MLflow run setup, artifact staging, and checkpoint resolution for the training workflow."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from neuralls.composition.assignments.assembler import AssignmentIdentity
from neuralls.composition.assignments.runtime_dataset_contract import RuntimeDatasetContract
from neuralls.composition.tracking.run_specs import build_training_run_spec, training_run_name
from neuralls.composition.tracking.services import TrackingServices
from neuralls.domain.presentation.run_names import NamedRun, TrainingPresentation
from neuralls.platform.config.models.dataset_source import DatasetSource, source_file
from neuralls.platform.config.tracking_store import (
    ServerStore,
    SqliteStore,
    TrackingStore,
    TrackingUriError,
    parse_tracking_store,
)
from neuralls.platform.reporting.training_diagnostics import (
    compute_diagnostics,
)
from neuralls.platform.storage.checkpoints import get_latest_checkpoint
from neuralls.platform.storage.training_artifacts import (
    coerce_jsonable,
    save_training_predictions,
)
from neuralls.platform.tracking.artifact_access import ArtifactLeaseManager
from neuralls.platform.tracking.artifact_selection import CHECKPOINT_ARTIFACT_DIR
from neuralls.platform.tracking.checkpoint_selection import find_single_checkpoint
from neuralls.platform.tracking.mlflow import MlflowRunConfig
from neuralls.platform.tracking.mlflow_client import (
    find_mlflow_run,
    log_diagnostics_to_mlflow,
)
from neuralls.platform.tracking.model_registry import upload_checkpoint_artifacts
from neuralls.platform.tracking.run_names import (
    render_training_dataset,
    render_training_subject,
    run_name_text,
)

BEST_CHECKPOINT_ARTIFACT_KEY = "best_checkpoint"
LAST_CHECKPOINT_ARTIFACT_KEY = "last_checkpoint"
RETAINED_CHECKPOINTS_DIR_NAME = "retained-checkpoints"
REPORTED_TRACKING_URI_METRIC = "mlflow_tracking_uri"
"""Key of the tracking URI dlkit reports in a training result's ``metrics``."""


class TrackingStoreMismatchError(RuntimeError):
    """dlkit reports tracking a run to a store other than the session's.

    The session patched its store into the job's settings, so a different reported URI means
    the run landed where neither the reuse check nor the report will look for it.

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


@dataclass(frozen=True, slots=True)
class MlflowCoordinates:
    """The three values that together address one MLflow run.

    Attributes:
        tracking_store: MLflow tracking store the run lives in.
        experiment_id: MLflow experiment id owning the run.
        run_id: MLflow run id.
    """

    tracking_store: TrackingStore
    experiment_id: str
    run_id: str


def _build_training_run_config(
    *,
    identity: AssignmentIdentity,
    presentation: TrainingPresentation,
    experiment_name: str,
    workspace_root: Path,
    include_timestamp: bool = True,
) -> MlflowRunConfig:
    """Build the execute()-time MLflow run config for training.

    Args:
        identity: Resolved assignment identity. A run is tagged with the
            structured training tags only when its assignment, dataset, and job
            registry ids are all present; otherwise it falls back to a bare,
            untagged run.
        presentation: What the run trains and the notation its name is rendered with.
        experiment_name: The case config's MLflow experiment.
        workspace_root: Root directory for the training workspace.
        include_timestamp: Whether to append a timestamp to the run name.
            False for batch runs, where the parent/sweep already disambiguates
            children without one.

    Returns:
        Fully configured MlflowRunConfig.
    """
    if identity.assignment_id and identity.dataset_registry_id and identity.job_registry_id:
        return build_training_run_spec(
            assignment_id=identity.assignment_id,
            dataset_id=identity.dataset_registry_id,
            job_id=identity.job_registry_id,
            presentation=presentation,
            experiment_name=experiment_name,
            workspace_root=workspace_root,
            include_timestamp=include_timestamp,
        )
    return MlflowRunConfig(
        experiment_name=experiment_name,
        name=training_run_name(presentation, include_timestamp=include_timestamp),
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


def _resolve_mlflow_run_ids(
    *,
    tracking: TrackingServices,
    training_result: Any,
    tracking_store: TrackingStore,
    experiment_name: str,
    run: NamedRun,
) -> MlflowCoordinates | None:
    """Resolve the experiment ID and run ID of a training run in the session's store.

    The store is the session's: the session patched it into the job's settings, so it is
    the one the run lives in. A tracking URI dlkit reports in its metrics must name that
    same store.

    Args:
        tracking: Source of the client that looks the run up.
        training_result: DLKit training result object.
        tracking_store: The session's store, which the job tracked to.
        experiment_name: MLflow experiment name for fallback lookup.
        run: Typed MLflow run name for fallback lookup.

    Returns:
        The run's `MlflowCoordinates`, or None if unresolvable.

    Raises:
        TrackingStoreMismatchError: dlkit reports a tracking URI of another store. The dlkit
            run is deliberately left unmarked: it lives in that other store, which this
            session does not write to.
    """
    metrics = getattr(training_result, "metrics", {}) or {}
    reported_uri = metrics.get(REPORTED_TRACKING_URI_METRIC)
    if reported_uri is not None and not _names_store(reported_uri, tracking_store):
        raise TrackingStoreMismatchError(str(reported_uri), tracking_store.uri)
    experiment_id = metrics.get("mlflow_experiment_id")
    run_id = metrics.get("mlflow_run_id")
    if isinstance(experiment_id, str) and isinstance(run_id, str):
        return MlflowCoordinates(tracking_store, experiment_id, run_id)

    direct_run_id = getattr(training_result, "run_id", None)
    if isinstance(direct_run_id, str) and direct_run_id:
        try:
            resolved_experiment_id = (
                tracking.client(tracking_store).get_run(direct_run_id).info.experiment_id
            )
        except Exception:  # noqa: BLE001
            resolved_experiment_id = None
        if isinstance(resolved_experiment_id, str) and resolved_experiment_id:
            return MlflowCoordinates(tracking_store, resolved_experiment_id, direct_run_id)

    found = find_mlflow_run(
        tracking_uri=tracking_store.uri,
        experiment_name=experiment_name,
        run_name=run_name_text(run),
    )
    if found is None:
        return None

    fallback_experiment_id, fallback_run_id = found
    return MlflowCoordinates(tracking_store, fallback_experiment_id, fallback_run_id)


def create_fallback_training_run(
    *,
    tracking: TrackingServices,
    tracking_store: TrackingStore,
    experiment_name: str,
    run: NamedRun,
    tags: Mapping[str, str],
    checkpoint_path: Path,
) -> tuple[str, str]:
    """Create a training run directly through MlflowClient when DLKit leaves none behind."""
    client = tracking.client(tracking_store)
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(experiment_name)
    )
    created = client.create_run(
        experiment_id=experiment_id,
        tags={"mlflow.runName": run_name_text(run), **dict(tags)},
    )
    upload_checkpoint_artifacts(client, created.info.run_id, checkpoint_path)
    return experiment_id, created.info.run_id


def _log_training_context(
    *,
    tracking: TrackingServices,
    tracking_store: TrackingStore,
    run_id: str,
    assignment_id: str | None,
    presentation: TrainingPresentation,
    resolved_dataset_id: str,
    dataset_registry_id: str | None,
    job_registry_id: str | None,
) -> None:
    """Log stable ids and the rendered assignment label to the training MLflow run.

    Args:
        tracking: Source of the client that logs the parameters.
        tracking_store: MLflow tracking store of the run.
        run_id: Target MLflow run ID.
        assignment_id: Registry assignment ID, or None.
        presentation: What the run trains; rendered as the ``assignment_label`` param.
        resolved_dataset_id: Dataset identity resolved from the dataset config's own
            content — not necessarily equal to dataset_registry_id (the [[datasets]]
            lookup key). Logged under the stable "dataset_id" MLflow param key.
        dataset_registry_id: Registry dataset ID, or None.
        job_registry_id: Registry job ID, or None.
    """
    client = tracking.client(tracking_store)
    params: dict[str, str] = {
        "dataset_id": resolved_dataset_id,
        "dataset": render_training_dataset(presentation.subject, presentation.notation),
        "assignment_label": render_training_subject(presentation.subject, presentation.notation),
    }
    if assignment_id is not None:
        params["assignment_id"] = assignment_id
    if dataset_registry_id is not None:
        params["dataset_registry_id"] = dataset_registry_id
    if job_registry_id is not None:
        params["job_registry_id"] = job_registry_id
    for key, value in params.items():
        client.log_param(run_id, key, value)


def _extract_evaluation_arrays(
    all_numpy: Any,
    contract: RuntimeDatasetContract,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract prediction and target arrays from a normalized numpy payload.

    Args:
        all_numpy: Normalized numpy payload dict (predictions + targets).
        contract: Runtime dataset contract for key resolution.

    Returns:
        (y_pred, y_true) arrays, or None if the payload is absent or incomplete.
    """
    if not isinstance(all_numpy, Mapping):
        return None

    predictions_raw = all_numpy.get("predictions")
    targets_raw = all_numpy.get("targets")
    if not isinstance(predictions_raw, Mapping) or not isinstance(targets_raw, Mapping):
        return None

    y_pred_raw = predictions_raw.get(contract.prediction_name)
    y_true_raw = targets_raw.get(contract.target_name)
    if y_pred_raw is None or y_true_raw is None:
        return None

    y_pred = np.asarray(y_pred_raw)
    y_true = np.asarray(y_true_raw)
    if y_pred.size == 0 or y_true.size == 0:
        return None
    return y_pred, y_true


def _normalize_training_numpy_payload(
    all_numpy: Any,
    contract: RuntimeDatasetContract,
) -> Mapping[str, Any] | None:
    """Normalize DLKit prediction payloads into the local runtime contract once.

    Args:
        all_numpy: Raw DLKit numpy payload (may expose 'output' instead of the
            canonical prediction key).
        contract: Runtime dataset contract for key resolution.

    Returns:
        Normalized payload with predictions keyed by contract.prediction_name,
        or None if the payload structure is invalid.

    Raises:
        ValueError: If neither the canonical prediction key nor 'output' is found.
    """
    if not isinstance(all_numpy, Mapping):
        return None

    predictions_raw = all_numpy.get("predictions")
    targets_raw = all_numpy.get("targets")
    if not isinstance(predictions_raw, Mapping) or not isinstance(targets_raw, Mapping):
        return None

    if contract.prediction_name in predictions_raw:
        prediction_value = predictions_raw[contract.prediction_name]
    elif "output" in predictions_raw:
        prediction_value = predictions_raw["output"]
    else:
        raise ValueError(
            "Training prediction payload must expose either the canonical prediction key "
            f"'{contract.prediction_name}' or the DLKit boundary key 'output'."
        )

    normalized = dict(all_numpy)
    normalized["predictions"] = {contract.prediction_name: prediction_value}
    normalized["targets"] = dict(targets_raw)
    return normalized


def _get_normalized_training_numpy_payload(
    training_result: Any,
    contract: RuntimeDatasetContract,
) -> Mapping[str, Any] | None:
    """Read and normalize DLKit numpy payloads when the result exposes them.

    Args:
        training_result: DLKit training result object.
        contract: Runtime dataset contract for key resolution.

    Returns:
        Normalized payload, or None if the result has no to_numpy() method.
    """
    to_numpy = getattr(training_result, "to_numpy", None)
    if not callable(to_numpy):
        return None
    return _normalize_training_numpy_payload(to_numpy(), contract)


def _log_training_evaluation(
    tracking_store: TrackingStore,
    run_id: str,
    numpy_payload: Mapping[str, Any] | None,
    metrics_dir: Path,
    contract: RuntimeDatasetContract,
) -> None:
    """Compute diagnostics from training predictions and log to an existing MLflow run.

    Uses the predictions and targets already captured by trainer.predict() during
    training. Delegates MLflow logging to a dedicated helper; plots come from DLKit's
    ``[plots]`` callbacks.

    Args:
        tracking_store: MLflow tracking store of the run.
        run_id: Existing MLflow run ID to reopen.
        numpy_payload: Normalized DLKit prediction/target payload.
        metrics_dir: Directory the diagnostics JSON is written into.
        contract: Runtime dataset contract for array key resolution.
    """
    selected = _extract_evaluation_arrays(numpy_payload, contract)
    if selected is None:
        logger.warning(
            "Skipping training diagnostics logging: unable to resolve prediction/target arrays."
        )
        return

    y_pred, y_true = selected
    try:
        diagnostics = compute_diagnostics(y_pred, y_true)
        log_diagnostics_to_mlflow(tracking_store.uri, run_id, diagnostics)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / "training_diagnostics.json").write_text(
            json.dumps({k: float(v) for k, v in diagnostics.metrics.items()}, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Skipping MLflow diagnostics logging for run {}: {}",
            run_id,
            exc,
        )


def _stage_training_artifacts(
    *,
    workspace: Any,
    training_result: Any,
    numpy_payload: Mapping[str, Any] | None,
    job_config_path: Path,
    data_source: DatasetSource,
) -> None:
    """Stage full training artifacts into the workspace for MLflow upload.

    Args:
        workspace: Assignment workspace (provides root_dir, predictions_dir).
        training_result: DLKit training result object.
        numpy_payload: Normalized prediction/target payload.
        job_config_path: Path to the job TOML config.
        data_source: The dataset config source; its file (the config or the sweep spec) is
            staged under its own name, where evaluation finds it again.
    """
    config_dir = workspace.root_dir / "config"
    metrics_dir = workspace.root_dir / "metrics"
    config_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(job_config_path, config_dir / job_config_path.name)
    data_file = source_file(data_source)
    shutil.copy2(data_file, config_dir / data_file.name)

    metrics_payload = getattr(training_result, "metrics", {}) or {}
    (metrics_dir / "training_result_metrics.json").write_text(
        json.dumps(coerce_jsonable(metrics_payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    save_training_predictions(
        training_result,
        workspace.predictions_dir,
        numpy_payload=numpy_payload,
    )


def _resolve_mlflow_training_checkpoint(
    *,
    run_id: str,
    artifact_leases: ArtifactLeaseManager,
) -> Path:
    """Resolve checkpoint artifacts for a completed MLflow run.

    Args:
        run_id: MLflow run ID whose checkpoints to resolve.
        artifact_leases: Lease manager that owns any temporary materialization.

    Returns:
        Path to the single checkpoint file found under the resolved artifacts.

    Raises:
        RuntimeError: If MLflow artifact resolution fails.
    """
    try:
        checkpoint_root = artifact_leases.resolve_dir(run_id, CHECKPOINT_ARTIFACT_DIR).path
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve checkpoints for run '{run_id}' from MLflow: {exc}"
        ) from exc
    return find_single_checkpoint(checkpoint_root)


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


def _resolve_training_checkpoint(
    *,
    training_result: Any,
    workspace: Any,
    run_id: str,
    artifact_leases: ArtifactLeaseManager,
) -> Path:
    """Resolve the produced checkpoint from local artifacts or a concrete MLflow lease.

    Args:
        training_result: DLKit training result object.
        workspace: Assignment workspace (provides checkpoint_dir, root_dir).
        run_id: MLflow run ID for artifact fallback.
        artifact_leases: Required lease manager for MLflow artifact fallback.

    Returns:
        Path to the resolved checkpoint file.

    Raises:
        RuntimeError: If no checkpoint is found through any mechanism.
    """
    local_checkpoint = _resolve_local_training_checkpoint(
        training_result=training_result,
        workspace=workspace,
    )
    if local_checkpoint is not None:
        return local_checkpoint

    logger.info(
        "Checkpoint missing locally for run {}. Resolving from MLflow artifacts.",
        run_id,
    )
    return _resolve_mlflow_training_checkpoint(
        run_id=run_id,
        artifact_leases=artifact_leases,
    )
