"""Typed MLflow helpers for resolving the tracking store and lightweight logging."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from dlkit.infrastructure.io import url_resolver
from loguru import logger
from mlflow.tracking import MlflowClient

from neuralls.domain.presentation.run_names import NamedRun
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import (
    TRACKING_URI_ENV_VAR,
    ResolvedTracking,
    ServerStore,
    SqliteStore,
    TrackingSource,
    TrackingStore,
    resolve_tracking,
)
from neuralls.platform.tracking.run_names import run_name_text
from neuralls.platform.tracking.run_writer import RunStatus
from neuralls.shared.constants import PROJECT_NAME, PROJECT_TAG


@dataclass(frozen=True, slots=True)
class MlflowRunConfig:
    """Declarative MLflow run settings."""

    experiment_name: str
    name: NamedRun
    tags: Mapping[str, str]
    workspace_root: Path


_LOCAL_ARTIFACT_SCHEME = "file"


def quote_filter_value(value: str) -> str:
    """Escape one string value for MLflow search filters."""
    return value.replace("\\", "\\\\").replace("'", "\\'")


def resolve_runtime_tracking(settings: NeurallsSettings) -> ResolvedTracking:
    """The store this process tracks to: ``MLFLOW_TRACKING_URI``, else the profile, else sqlite.

    Args:
        settings: Settings whose ``tracking_store`` is the active profile's store and whose
            ``output_dir`` holds the sqlite fallback, ``<output_dir>/mlruns/mlflow.db``.
    """
    return resolve_tracking(
        env_uri=os.environ.get(TRACKING_URI_ENV_VAR),
        profile_store=settings.tracking_store,
        output_root=settings.output_dir,
    )


def resolve_session_tracking(settings: NeurallsSettings) -> ResolvedTracking:
    """`resolve_runtime_tracking` for a session, which logs the store and its source once.

    Every stage falls back to the same database, under ``settings.output_dir``. The fallback
    is logged as a warning that names the fix: a machine meant to share one store across
    stages and cases should name it in its profile.
    """
    resolved = resolve_runtime_tracking(settings)
    match resolved.source:
        case TrackingSource.FALLBACK:
            logger.warning(
                "MLflow tracking store: {}. No MLFLOW_TRACKING_URI and no profile store; set "
                "this machine's store with `neuralls config set tracking-uri <uri>`.",
                resolved.describe(),
            )
        case TrackingSource.FROM_ENV | TrackingSource.FROM_PROFILE:
            logger.info("MLflow tracking store: {}", resolved.describe())
        case _ as unreachable:
            assert_never(unreachable)
    return resolved


def mlflow_environment(store: TrackingStore) -> dict[str, str]:
    """The process variable that points MLflow's default store at *store*.

    It covers library code that opens MLflow without naming a URI. dlkit does not read it:
    a dlkit job tracks to its settings' ``tracking.uri``, which the stages patch from the
    same store.
    """
    return {TRACKING_URI_ENV_VAR: store.uri}


SERVER_ARTIFACT_SCHEME = "mlflow-artifacts"
"""Scheme of a location the tracking server's artifact proxy resolves under its own root."""


def experiment_artifact_location(store: TrackingStore, experiment_name: str) -> str:
    """Artifact location of the new experiment ``experiment_name`` in ``store``.

    A sqlite store has no server, so its experiments keep their artifacts in the store's
    ``artifact_root``; MLflow would otherwise default to ``./mlruns`` under the working
    directory. Every server is treated as artifact-proxied: an experiment's artifacts go to
    ``mlflow-artifacts:/<experiment name>``, so a ``neuralls/<case>/<config>`` experiment
    lands under ``neuralls/`` of the server's artifact root, apart from other projects.
    """
    match store:
        case SqliteStore():
            return url_resolver.build_uri(store.artifact_root, scheme="file")
        case ServerStore():
            return f"{SERVER_ARTIFACT_SCHEME}:/{experiment_name}"
        case _ as unreachable:
            assert_never(unreachable)


def _assert_remote_artifact_location(
    *,
    store: TrackingStore,
    experiment_name: str,
    artifact_location: str | None,
) -> None:
    """Fail loudly if a server-tracked experiment's artifacts resolve to a local path.

    An experiment's ``artifact_location`` is fixed at creation time and MLflow
    provides no API to change it afterward. If an experiment was ever created
    with a local ``file://`` location (e.g. by the CWD-fallback bug this
    guards against), every future run into it keeps writing local files no
    matter how correctly tracking is configured — silently. Catch that here,
    before any run/upload happens, instead of letting it recreate hashed
    local directories.
    """
    match store:
        case SqliteStore():
            return
        case ServerStore():
            if artifact_location is None:
                return
            if url_resolver.scheme(artifact_location) != _LOCAL_ARTIFACT_SCHEME:
                return
        case _ as unreachable:
            assert_never(unreachable)
    raise RuntimeError(
        f"MLflow experiment {experiment_name!r} has a local artifact_location "
        f"({artifact_location!r}) despite using remote tracking at {store.uri!r}. "
        "This is permanent — MLflow experiments' artifact_location cannot be "
        "changed after creation. Delete and recreate the experiment on the "
        "server (mlflow.delete_experiment + a fresh mlflow.create_experiment "
        "with no local artifact_location), or rename the case config file or its "
        "directory, which name the experiment, to start a fresh, correctly-configured one."
    )


def ensure_experiment(name: str, store: TrackingStore) -> str:
    """Create or reuse an experiment in *store* and return its id.

    A new experiment's artifact location comes from `experiment_artifact_location`: a
    server's proxy keeps them under the experiment's name, a sqlite store in its
    ``artifact_root``.
    """
    return ensure_experiment_on(MlflowClient(tracking_uri=store.uri), name, store)


def ensure_experiment_on(client: MlflowClient, name: str, store: TrackingStore) -> str:
    """`ensure_experiment` through ``client``, a client bound to ``store``."""
    existing = client.get_experiment_by_name(name)
    if existing:
        _assert_remote_artifact_location(
            store=store,
            experiment_name=name,
            artifact_location=existing.artifact_location,
        )
        return existing.experiment_id
    experiment_id = client.create_experiment(
        name=name,
        artifact_location=experiment_artifact_location(store, name),
    )
    created = client.get_experiment(experiment_id)
    _assert_remote_artifact_location(
        store=store,
        experiment_name=name,
        artifact_location=created.artifact_location,
    )
    return experiment_id


def create_session_parent_run(
    *,
    store: TrackingStore,
    run: NamedRun,
    tags: Mapping[str, str],
    experiment_name: str,
) -> str:
    """Create a non-active MLflow parent run wrapping one batch session.

    Uses a raw ``MlflowClient.create_run`` rather than ``mlflow.start_run`` so the
    parent never becomes the process's active run — callers that hand off to
    out-of-process/independent run creators (e.g. dlkit) rely on the parent
    staying inactive so their own run creation doesn't conflict with it.

    Args:
        store: Tracking store the experiment and the run live in.
        run: Typed name of the session parent run, rendered here.
        tags: MLflow tags to attach to the parent run.
        experiment_name: Experiment to create the run under.

    Returns:
        The new parent run's UUID.
    """
    experiment_id = ensure_experiment(experiment_name, store)
    client = MlflowClient(tracking_uri=store.uri)
    parent_run = client.create_run(
        experiment_id=experiment_id,
        tags={"mlflow.runName": run_name_text(run), **tags, PROJECT_TAG: PROJECT_NAME},
    )
    return parent_run.info.run_id


def finalize_session_parent_run(*, store: TrackingStore, run_id: str, status: RunStatus) -> None:
    """Terminate a session parent run created via ``create_session_parent_run``."""
    MlflowClient(tracking_uri=store.uri).set_terminated(run_id, status=status)
