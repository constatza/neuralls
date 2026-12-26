"""``neuralls publish``: log a report directory and the results it read as one MLflow session.

MLflow is written only here. A report directory (``reports/<case>/<config>``) and the result
directories its ``methods.toml`` lists are files the pipeline made; publishing reads them back
and logs them into the experiment ``neuralls/<case>/<config>`` as the tree a compare session
always had: a session run, one child per method result, and a report root under the session
with one nested run per matrix set and RHS type.

Every read and check comes before the first write (`verified_report.py`), and the tracking store
is opened only after them. The md5s are checked once more before the session is finished, so files
a pipeline run replaced during the upload fail it. A report is published once: the session carries
the report's ``content_digest``, and publishing a report whose digest a finished session already
carries writes nothing. A publish that stops part way leaves its session FAILED, which does not
count: the report is published again. `session_runs.py` says what each run holds.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from mlflow.tracking import MlflowClient

from neuralls.composition.publishing.locked_outs import (
    locked_directory,
)
from neuralls.composition.publishing.session_runs import log_session, open_session, session_stamp
from neuralls.composition.publishing.verified_report import Superseded, report_key, verified_report
from neuralls.domain.pipeline.lock import ExperimentLocks
from neuralls.domain.pipeline.revision import (
    LockCommit,
)
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.pipeline_files import (
    DATA_LOCK,
    experiment_lock,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dvc_files import read_experiment_stages
from neuralls.platform.storage.dvc_lock import read_experiment_locks
from neuralls.platform.tracking.mlflow import resolve_session_tracking
from neuralls.platform.tracking.publish_store import MlflowPublishStore
from neuralls.platform.tracking.run_writer import (
    MlflowRunWriter,
    RunWriter,
)
from neuralls.platform.tracking.runtime_environment import lock_commit
from neuralls.shared.digest import Digest


@dataclass(frozen=True, slots=True)
class Published:
    """The report was logged as a new session."""

    session_run_id: str


@dataclass(frozen=True, slots=True)
class AlreadyPublished:
    """A finished session already holds the report; nothing was written."""

    session_run_id: str


type PublishOutcome = Published | AlreadyPublished | Superseded
"""What publishing a report did."""


class PublishStore(Protocol):
    """The tracking store's lookups beside the run writes: experiments and earlier publishes."""

    def experiment(self, name: str) -> str:
        """The id of the experiment ``name``, created if new."""
        ...

    def published_session(self, experiment_id: str, report_digest: Digest) -> str | None:
        """The finished session published from the report of ``report_digest``, if any."""
        ...


@dataclass(frozen=True, slots=True)
class PublishTracking:
    """One opened tracking store: its lookups and its run writes."""

    store: PublishStore
    writer: RunWriter


class PublishInterruptedError(RuntimeError):
    """A publish stopped after its session was created; the session is marked FAILED.

    A FAILED session does not count as a publish, so publishing the report again starts a
    new session.

    Attributes:
        directory: The report directory.
        session_run_id: The failed session's run.
    """

    def __init__(self, directory: Path, session_run_id: str, cause: Exception) -> None:
        self.directory = directory
        self.session_run_id = session_run_id
        super().__init__(
            f"publishing '{directory}' stopped part way ({type(cause).__name__}: {cause}); "
            f"its session run {session_run_id} is marked FAILED and the next publish starts anew"
        )


def publish_report(
    directory: Path,
    checkout: CheckoutRoot,
    open_tracking: Callable[[], PublishTracking],
    started: datetime,
    lock_commit: LockCommit,
    locks: ExperimentLocks,
    rendered: Collection[StageName],
) -> PublishOutcome:
    """Log the report in ``directory`` and the results it read, unless it is already published.

    A report the experiment moved past is `Superseded`, by the rendered stages and the locks alone:
    once the report directory is the locked one, a listed method without a stage or a compare stage
    of a method it does not list makes it so, and once the lock records every method it lists, an input written again. No result is read.

    Args:
        directory: The report directory, ``reports/<case>/<config>`` of ``checkout``.
        checkout: The checkout holding the report and its results.
        open_tracking: Opens the tracking store. Called once every check has passed, because
            opening a sqlite store creates it.
        started: When the publish started.
        lock_commit: Which commit's locks record the results, tagged on the session,
            and its ``mlflow.source.git.commit`` when it is `LockAt` a commit.
        locks: The locks of the report's experiment and of the data stages. The report and
            every listed result must be the outs they record; the entries of the compare and
            report stages, and of the data stages they read, are logged as the session's
            `LOCK_ARTIFACT_FILE`.
        rendered: The stages the experiment's ``dvc.yaml`` declares.

    Raises:
        NotAReportDirectoryError: ``directory`` is not ``reports/<case>/<config>``.
        IncompleteReportError: The report has no figure index.
        UnlockedOutError: The lock does not record the report or the result of a listed method,
            one listed as missing too: DVC runs no report whose dep is missing.
        AbsentOutError: A listed result is recorded but not in the checkout.
        ChangedOutError: The report or a listed result is not the out the lock records.
        DvcNotInstalledError: The environment has no DVC to compute an out's md5 with.
        ResultDigestMismatchError: A listed result changed after the report read it.
        ListedOutcomeMismatchError: A result holds another outcome than the report lists.
        IncompleteRunNamesError: ``run_names.toml`` names not every method or scope.
        UnknownScopeDirectoryError: A file lies in a scope directory no scope names.
        NoCompletedMethodError: The report lists no completed method.
        PublishInterruptedError: After the session was created a write failed, or the report or
            a result was no longer the locked out (caused by `ChangedOutError` or
            `AbsentOutError`).
    """
    report = verified_report(directory, checkout, locks, rendered)
    if isinstance(report, Superseded):
        return report
    stamp = session_stamp(report, started, lock_commit, locks)
    tracking = open_tracking()
    writer = tracking.writer
    experiment_id = tracking.store.experiment(report.key.experiment_name)
    match tracking.store.published_session(experiment_id, report.digest):
        case str() as session_run_id:
            return AlreadyPublished(session_run_id)
        case None:
            pass
    with open_session(writer, experiment_id, report, stamp) as session_run_id:
        try:
            log_session(writer, experiment_id, session_run_id, report, stamp)
            for out in report.outs:
                locked_directory(out, checkout.path)
        except Exception as error:
            raise PublishInterruptedError(directory, session_run_id, error) from error
    return Published(session_run_id)


def publish_report_directory(directory: Path, settings: NeurallsSettings) -> PublishOutcome:
    """Publish the report in ``directory`` to this machine's tracking store.

    Raises:
        GitCommandError: git cannot tell which commit holds the experiment's locks;
            nothing is published.
        NoExperimentLockError: DVC ran no stage of the experiment in this checkout.
        InvalidDvcLockError: A lock is not DVC's lock document.
        InvalidDvcFileError: The experiment's ``dvc.yaml`` cannot be read.
        Every error of `publish_report`.
    """
    checkout = find_checkout_root(directory)
    key = report_key(directory, checkout)
    locks = read_experiment_locks(checkout.path, key)

    def open_tracking() -> PublishTracking:
        store = resolve_session_tracking(settings).store
        client = MlflowClient(tracking_uri=store.uri)
        return PublishTracking(MlflowPublishStore(store, client), MlflowRunWriter(client))

    return publish_report(
        directory,
        checkout,
        open_tracking,
        datetime.now(),
        lock_commit(checkout.path, experiment_lock(key), DATA_LOCK),
        locks,
        read_experiment_stages(checkout.path, key),
    )
