"""Run discovery for a comparison session: its method children and their stored artifacts.

The one place that knows how method runs are tagged and where their artifacts live, so the
compare reuse gate and the report workflow cannot disagree about either.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from mlflow.entities import Run
from mlflow.tracking import MlflowClient

from neuralls.domain.presentation.run_names import COMPARISON_SESSION_PHASE
from neuralls.platform.reporting.benchmark_events import (
    METHOD_ARTIFACT_DIR,
    MethodBenchmarkArtifacts,
)
from neuralls.platform.reporting.stored_benchmark import MethodDirectory
from neuralls.platform.tracking.mlflow import quote_filter_value
from neuralls.platform.tracking.run_writer import PARENT_RUN_TAG
from neuralls.shared.types import PreconditionerName, RunId, SessionRunId

METHOD_PHASE: Final = "comparison_method"
METHOD_ID_TAG: Final = "method_id"
"""The method child's tag holding its method name, set when the child is created."""
_FINISHED: Final = "FINISHED"
REQUIRED_METHOD_ARTIFACTS = frozenset(MethodBenchmarkArtifacts.file_names())
_NEWEST_FIRST = ["attributes.start_time DESC", "attributes.run_id ASC"]


class MethodArtifactsMissingError(ValueError):
    """A method run lacks part of its required artifact set."""

    def __init__(self, run_id: str, missing: list[str]) -> None:
        self.run_id = run_id
        self.missing = missing
        super().__init__(f"method run {run_id} is missing artifacts {missing}")


def method_artifact_paths(client: MlflowClient, run_id: str) -> dict[str, str]:
    """Artifact file name -> artifact path, for the files a method run logged."""
    return {
        info.path.rsplit("/", 1)[-1]: info.path
        for info in client.list_artifacts(run_id, path=METHOD_ARTIFACT_DIR)
        if not info.is_dir
    }


def _method_children(client: MlflowClient, session_run_id: SessionRunId) -> list[Run]:
    """Every method child of a session, whatever its status, oldest first."""
    experiment_id = client.get_run(session_run_id).info.experiment_id
    clauses = [
        f"tags.`phase` = '{METHOD_PHASE}'",
        f"tags.`{PARENT_RUN_TAG}` = '{quote_filter_value(session_run_id)}'",
    ]
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=" and ".join(clauses),
        order_by=_NEWEST_FIRST,
    )
    return list(reversed(runs))


def session_method_runs(client: MlflowClient, session_run_id: SessionRunId) -> list[Run]:
    """The FINISHED method children of a session, oldest first."""
    return [run for run in _method_children(client, session_run_id) if run.info.status == _FINISHED]


def session_unfinished_method_runs(
    client: MlflowClient, session_run_id: SessionRunId
) -> dict[PreconditionerName, RunId]:
    """Each method of the session whose method child did not finish, mapped to that run.

    A failed, killed or still RUNNING child (its process crashed) stores no artifacts, so only
    its method tag tells the report which method it was. Of several such children of one
    method, the newest is kept.
    """
    return {
        PreconditionerName(run.data.tags[METHOD_ID_TAG]): RunId(run.info.run_id)
        for run in _method_children(client, session_run_id)
        if run.info.status != _FINISHED
    }


def download_session_methods(
    client: MlflowClient, session_run_id: SessionRunId, destination: Path
) -> list[MethodDirectory]:
    """Download every method child's artifacts; return each local directory with its run id.

    Raises:
        ValueError: The session has no FINISHED method child.
        MethodArtifactsMissingError: A method child lacks part of the required artifact set.
    """
    runs = session_method_runs(client, session_run_id)
    if not runs:
        raise ValueError(f"session {session_run_id} has no finished method runs")
    directories: list[MethodDirectory] = []
    for run in runs:
        run_id = run.info.run_id
        paths = method_artifact_paths(client, run_id)
        missing = sorted(REQUIRED_METHOD_ARTIFACTS - paths.keys())
        if missing:
            raise MethodArtifactsMissingError(run_id, missing)
        local = client.download_artifacts(
            run_id, path=METHOD_ARTIFACT_DIR, dst_path=str(destination / run_id)
        )
        directories.append(
            MethodDirectory(RunId(run_id), Path(local), run.data.tags["method_config_digest"])
        )
    return directories


def latest_session_run_id(client: MlflowClient, experiment_name: str) -> SessionRunId:
    """The newest FINISHED comparison session in a case config's experiment.

    The experiment already is the config, so no path tag is filtered on: the absolute
    ``case_config_path`` differs between machines that share one store.

    Raises:
        ValueError: The experiment or a finished session in it does not exist.
    """
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"experiment {experiment_name!r} does not exist; run `neuralls compare`")
    clauses = [
        "attributes.status = 'FINISHED'",
        f"tags.`phase` = '{COMPARISON_SESSION_PHASE}'",
    ]
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=" and ".join(clauses),
        order_by=_NEWEST_FIRST,
        max_results=1,
    )
    if not runs:
        raise ValueError(
            f"no finished comparison session in {experiment_name!r}; run `neuralls compare`"
        )
    return SessionRunId(runs[0].info.run_id)
