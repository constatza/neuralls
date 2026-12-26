"""The runs one published report is logged as: its session, one per method, and the report tree.

The session carries the report's ``content_digest``, the revisions and the machine its methods ran
with, and the locks its results were recorded in: the ``dvc.lock`` entries of the experiment's
compare and report stages, and of the data stages they read, are logged beside it, and when one
commit holds those locks it is the session's git commit. Everything logged was read and checked
before (`verified_report.py`), so nothing here refuses a report but one without a completed method.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Final, assert_never

from neuralls.composition.publishing.verified_report import (
    Artifact,
    CompletedMethod,
    FailedMethod,
    MethodRun,
    ScopeArtifact,
    ScopeMetrics,
    VerifiedReport,
)
from neuralls.composition.tracking.run_specs import (
    STARTED_AT_TAG,
    iso_timestamp,
    root_run_tags,
    title_tags,
)
from neuralls.domain.pipeline.lock import ExperimentLocks
from neuralls.domain.pipeline.revision import (
    LockAt,
    LockCommit,
    LockModified,
    NoTrackedLock,
)
from neuralls.domain.presentation.run_names import (
    COMPARISON_SESSION_PHASE,
    REPORT_PHASE,
    MixedRevisions,
    OneRevision,
    SessionPhase,
    SessionRevision,
    SessionRunName,
    session_revision,
    session_stage,
)
from neuralls.domain.solver.models.report_scope import AllMatrixSets
from neuralls.domain.solver.reporting.report_levels import level_of_scope
from neuralls.platform.reporting.report_sink import (
    ROOT_SCOPE_DIR,
)
from neuralls.platform.reporting.stored_benchmark import (
    NoCompletedMethodError,
)
from neuralls.platform.storage.dvc_lock import locks_document
from neuralls.platform.tracking.method_run import (
    ENVIRONMENT_PARAM_PREFIX,
    WorkloadOutcome,
    failure_tags,
    method_tags,
)
from neuralls.platform.tracking.publish_store import REPORT_DIGEST_TAG
from neuralls.platform.tracking.run_names import render_session_run_name
from neuralls.platform.tracking.run_writer import (
    GIT_COMMIT_TAG,
    RunWriter,
    open_run,
)
from neuralls.platform.tracking.scope_params import REPORT_LEVEL_KEY, scope_params
from neuralls.platform.tracking.scope_run_tree import MlflowRunTree, ScopeRunTree
from neuralls.shared.runtime_environment import (
    MachineEnvironment,
    Unreported,
    encode_machine,
    encode_revision,
)

REVISION_TAG: Final = "neuralls.revision"
"""Session tag holding the revision its methods ran at; several are sorted and comma-joined."""


LOCK_COMMIT_TAG: Final = "neuralls.lock_commit"
"""Session tag naming the commit whose locks record the results published (`LockAt`),
or `LOCK_MODIFIED_TEXT` / `NO_TRACKED_LOCK_TEXT` when no commit holds them."""


LOCK_MODIFIED_TEXT: Final = "modified"
"""`LOCK_COMMIT_TAG` of a checkout where the experiment's or the data stages' lock differs from the commit's."""


NO_TRACKED_LOCK_TEXT: Final = "untracked"
"""`LOCK_COMMIT_TAG` of a checkout whose git does not track the experiment's lock."""


MACHINE_TAG: Final = "neuralls.machine"
"""Session tag holding the host its methods were timed on."""


LOCK_ARTIFACT_FILE: Final = "dvc.lock.json"
"""Session artifact holding the ``dvc.lock`` entries of the experiment's compare and report
stages and of the data stages they read: the md5 of every dep and out of the results."""


@dataclass(frozen=True, slots=True)
class SessionStamp:
    """When the publish started, what it ran at, and the checkout commit it was published from.

    Attributes:
        locks: The ``dvc.lock`` entries of the experiment's stages and of the data they read.
    """

    started: datetime
    revision: SessionRevision
    machine: MachineEnvironment
    lock_commit: LockCommit
    locks: ExperimentLocks

    def run_name(self, phase: SessionPhase) -> str:
        """The name of a root run: its stage, the start and its revision."""
        return render_session_run_name(
            SessionRunName(session_stage(phase), self.started, self.revision)
        )


def session_stamp(
    report: VerifiedReport, started: datetime, lock_commit: LockCommit, locks: ExperimentLocks
) -> SessionStamp:
    """The session's start, revision, machine, lock commit and its case's lock entries.

    The report already required its completed methods to share one machine, and their
    results are unchanged since, so the first one's machine is every one's.

    Raises:
        NoCompletedMethodError: No result completed.
    """
    completed = [m.environment for m in report.methods if isinstance(m, CompletedMethod)]
    if not completed:
        raise NoCompletedMethodError
    revision = session_revision(environment.revision for environment in completed)
    return SessionStamp(
        started, revision, completed[0].machine, lock_commit, locks.recording(report.stages)
    )


def _revision_tag(revision: SessionRevision) -> str:
    """The ``neuralls.revision`` value: the revision, several comma-joined, or ``unknown``."""
    match revision:
        case OneRevision(revision=one):
            return encode_revision(one)
        case MixedRevisions(revisions=several):
            return ",".join(encode_revision(each) for each in several)
        case Unreported():
            return str(revision)
        case unreachable:
            assert_never(unreachable)


def _lock_commit_tag(lock: LockCommit) -> str:
    """The ``neuralls.lock_commit`` value: the commit, or why no commit holds the lock."""
    match lock:
        case LockAt(commit=commit):
            return commit
        case LockModified():
            return LOCK_MODIFIED_TEXT
        case NoTrackedLock():
            return NO_TRACKED_LOCK_TEXT
        case unreachable:
            assert_never(unreachable)


def _git_commit_tags(lock: LockCommit) -> dict[str, str]:
    """``mlflow.source.git.commit`` naming the lock commit, when one commit holds the lock.

    Without it MLflow tags the commit of the publishing process's own checkout, which need not
    hold the lock the results were recorded in.
    """
    match lock:
        case LockAt(commit=commit):
            return {GIT_COMMIT_TAG: commit}
        case LockModified() | NoTrackedLock():
            return {}
        case unreachable:
            assert_never(unreachable)


def open_session(
    writer: RunWriter, experiment_id: str, report: VerifiedReport, stamp: SessionStamp
) -> AbstractContextManager[str]:
    """The compare session run, tagged with what it was published from."""
    tags = {
        **root_run_tags(COMPARISON_SESSION_PHASE, report.key),
        **title_tags(report.names.session),
        REPORT_DIGEST_TAG: str(report.digest),
        REVISION_TAG: _revision_tag(stamp.revision),
        LOCK_COMMIT_TAG: _lock_commit_tag(stamp.lock_commit),
        **_git_commit_tags(stamp.lock_commit),
        MACHINE_TAG: str(stamp.machine.host),
        STARTED_AT_TAG: iso_timestamp(stamp.started),
    }
    return open_run(writer, experiment_id, stamp.run_name(COMPARISON_SESSION_PHASE), tags)


def log_session(
    writer: RunWriter,
    experiment_id: str,
    session_run_id: str,
    report: VerifiedReport,
    stamp: SessionStamp,
) -> None:
    """The session's machine params and lock entries, one run per method and the report tree."""
    writer.log_params(
        session_run_id,
        {
            f"{ENVIRONMENT_PARAM_PREFIX}{key}": value
            for key, value in encode_machine(stamp.machine).items()
        },
    )
    writer.log_dict(session_run_id, locks_document(stamp.locks), LOCK_ARTIFACT_FILE)
    for method in report.methods:
        _log_method(writer, experiment_id, session_run_id, method)
    _log_report(writer, experiment_id, session_run_id, report, stamp)


def _log_method(
    writer: RunWriter, experiment_id: str, session_run_id: str, method: MethodRun
) -> None:
    """One method run under the session.

    A completed method logs its params, metrics and files; a failed one its failure, as a
    failed run.
    """
    match method:
        case CompletedMethod(listed=listed, run_name=name, record=record, files=files):
            with open_run(
                writer,
                experiment_id,
                name,
                method_tags(listed, record.outcome),
                parent_run_id=session_run_id,
            ) as run_id:
                writer.log_params(run_id, record.params)
                writer.log_metrics(run_id, record.metrics)
                _log_artifacts(writer, run_id, files)
        case FailedMethod(listed=listed, run_name=name, failure=failure, files=files):
            with open_run(
                writer,
                experiment_id,
                name,
                {**method_tags(listed, WorkloadOutcome.FAILED), **failure_tags(failure)},
                parent_run_id=session_run_id,
                ended="FAILED",
            ) as run_id:
                _log_artifacts(writer, run_id, files)
        case unreachable:
            assert_never(unreachable)


def _log_artifacts(writer: RunWriter, run_id: str, artifacts: Iterable[Artifact]) -> None:
    """Each file at its directory of the run's artifacts; ``.`` is the artifact root."""
    for artifact in artifacts:
        folder = artifact.directory
        writer.log_artifact(
            run_id, artifact.path, None if folder == ROOT_SCOPE_DIR else folder.as_posix()
        )


def _log_report(
    writer: RunWriter,
    experiment_id: str,
    session_run_id: str,
    report: VerifiedReport,
    stamp: SessionStamp,
) -> None:
    """The report root under the session and one nested run per scope below it."""
    root = AllMatrixSets()
    tags = {
        **root_run_tags(REPORT_PHASE, report.key),
        **title_tags(report.names.session),
        REPORT_LEVEL_KEY: level_of_scope(root).value,
    }
    with open_run(
        writer, experiment_id, stamp.run_name(REPORT_PHASE), tags, parent_run_id=session_run_id
    ) as root_run_id:
        writer.log_params(root_run_id, scope_params(root))
        tree = ScopeRunTree(MlflowRunTree(writer, experiment_id), report.names.scopes.__getitem__)
        for placement in report.placements:
            run_id = tree.run_id(placement.scope, root_run_id)
            match placement:
                case ScopeMetrics(metrics=metrics):
                    writer.log_metrics(run_id, metrics)
                case ScopeArtifact(artifact=artifact):
                    _log_artifacts(writer, run_id, (artifact,))
                case unreachable:
                    assert_never(unreachable)
