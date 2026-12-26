"""``neuralls publish``: log a report directory and the results it read as one MLflow session.

MLflow is written only here. A report directory (``reports/<case>/<config>``) and the result
directories its ``methods.toml`` lists are files the pipeline made; publishing reads them back
and logs them into the experiment ``neuralls/<case>/<config>`` as the tree a compare session
always had: a session run, one child per method result, and a report root under the session
with one nested run per matrix set and RHS type.

Only what DVC recorded is published: the report directory and each listed result directory must
have the md5 the experiment's ``dvc.lock`` records for that out, so neither a file edited by hand
nor a result written outside DVC is logged as a stage's. A report older than its inputs is
`Superseded` and skipped: the locks show that a compare stage or a data stage ran again after the
report, or a listed result, read its out.

Every read and check comes before the first write: the report must be complete (its
``figure_index.toml``, written last, is there), each listed result must still hold the
content the report read (its ``content_digest`` equals the one ``methods.toml`` records) and
the outcome it listed, and every params, metrics and file list a run logs is decoded up front.
So the published methods are the ones the published figures were drawn from. The tracking store
is opened only after these checks, and the md5s are checked once more before the session is
finished, so files a pipeline run replaced during the upload fail it. A report is
published once: the session carries the report's ``content_digest``, and publishing a report
whose digest a finished session already carries writes nothing. A publish that stops part way
leaves its session FAILED, which does not count: the report is published again.

The session names the locks its results were recorded in: the ``dvc.lock`` entries of the
experiment's compare and report stages, and of the data stages they read, are logged beside it,
and when one commit holds those locks it is the session's git commit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Final, Protocol, assert_never

from mlflow.tracking import MlflowClient

from neuralls.composition.publishing.locked_outs import (
    LockedOut,
    StageOut,
    locked_directory,
    locked_out,
)
from neuralls.composition.tracking.run_specs import (
    STARTED_AT_TAG,
    iso_timestamp,
    root_run_tags,
    title_tags,
)
from neuralls.domain.pipeline.lock import ExperimentLocks, NewerInput
from neuralls.domain.pipeline.operation import COMPARE, REPORT
from neuralls.domain.pipeline.revision import (
    LockAt,
    LockCommit,
    LockModified,
    NoTrackedLock,
)
from neuralls.domain.pipeline.stage import StageName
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
from neuralls.domain.solver.models.report_scope import AllMatrixSets, ReportScope
from neuralls.domain.solver.reporting.report_levels import level_of_scope
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.pipeline_files import (
    DATA_LOCK,
    experiment_lock,
    subject_stage,
    whole_stage,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.report_sink import (
    MATRIX_SETS_DIR,
    METHODS_FILE,
    METRICS_FILE,
    REPORTS_DIRNAME,
    RHS_TYPES_DIR,
    ROOT_SCOPE_DIR,
    ListedCompleted,
    ListedFailed,
    ListedMissing,
    ListedResult,
    read_methods_file,
    read_metrics_file,
    report_location,
    scope_directory,
)
from neuralls.platform.reporting.result_envelope import OutcomeTable
from neuralls.platform.reporting.run_names_file import RUN_NAMES_FILE, RunNames, read_run_names
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    NoCompletedMethodError,
    ResultDirectory,
    StoredResult,
    read_result_directory,
)
from neuralls.platform.storage.dvc_lock import locks_document, read_experiment_locks
from neuralls.platform.tracking.method_run import (
    ENVIRONMENT_PARAM_PREFIX,
    METHOD_ARTIFACT_DIR,
    CompletedRunRecord,
    WorkloadOutcome,
    completed_run_record,
    failure_tags,
    method_tags,
)
from neuralls.platform.tracking.mlflow import resolve_session_tracking
from neuralls.platform.tracking.publish_store import REPORT_DIGEST_TAG, MlflowPublishStore
from neuralls.platform.tracking.run_names import render_session_run_name
from neuralls.platform.tracking.run_writer import (
    GIT_COMMIT_TAG,
    MlflowRunWriter,
    RunWriter,
    open_run,
)
from neuralls.platform.tracking.runtime_environment import lock_commit
from neuralls.platform.tracking.scope_params import REPORT_LEVEL_KEY, scope_params
from neuralls.platform.tracking.scope_run_tree import MlflowRunTree, ScopeRunTree
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.runtime_environment import (
    MachineEnvironment,
    RuntimeEnvironment,
    Unreported,
    encode_machine,
    encode_revision,
)
from neuralls.shared.types import PreconditionerName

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
class Published:
    """The report was logged as a new session."""

    session_run_id: str


@dataclass(frozen=True, slots=True)
class AlreadyPublished:
    """A finished session already holds the report; nothing was written."""

    session_run_id: str


@dataclass(frozen=True, slots=True)
class Superseded:
    """The report, or a result it lists, is older than an input of it; nothing was written.

    Retiming a case, a report that failed and a rebuilt dataset all leave the locks so until the
    report runs again, so this is a state to pass over and not an error.

    Attributes:
        newer: The first input that was written again.
    """

    newer: NewerInput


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


class NotAReportDirectoryError(ValueError):
    """A directory to publish is not ``reports/<case>/<config>`` of its checkout.

    Attributes:
        directory: The directory given.
        checkout: The checkout it was resolved against.
    """

    def __init__(self, directory: Path, checkout: CheckoutRoot) -> None:
        self.directory = directory
        self.checkout = checkout
        super().__init__(
            f"'{directory}' is not a report directory: publish "
            f"'{REPORTS_DIRNAME}/<case>/<config>' of the checkout '{checkout.path}'"
        )


class IncompleteReportError(ValueError):
    """A report directory without its figure index: the report that wrote it never finished.

    Attributes:
        directory: The report directory.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        super().__init__(
            f"report '{directory}' has no {FIGURE_INDEX_FILE}: its report did not finish; "
            "re-run the report before publishing"
        )


class UnknownScopeDirectoryError(ValueError):
    """A file of a report lies under a matrix-set or RHS-type directory no named scope owns.

    Attributes:
        directory: The report directory.
        path: The file, relative to it.
    """

    def __init__(self, directory: Path, path: PurePosixPath) -> None:
        self.directory = directory
        self.path = path
        super().__init__(
            f"'{path}' of report '{directory}' lies in no scope its {RUN_NAMES_FILE} names; "
            "re-run the report before publishing"
        )


class ResultDigestMismatchError(ValueError):
    """A result directory changed after the report read it.

    Attributes:
        method: The method whose result changed.
        path: Its result directory, relative to the checkout.
        recorded: The digest the report recorded in ``methods.toml``.
        actual: The directory's digest now.
    """

    def __init__(
        self, method: PreconditionerName, path: PurePosixPath, recorded: Digest, actual: Digest
    ) -> None:
        self.method = method
        self.path = path
        self.recorded = recorded
        self.actual = actual
        super().__init__(
            f"result '{path}' of method {method!r} changed after the report read it "
            f"({recorded} recorded, {actual} now); re-run the report before publishing"
        )


class ListedOutcomeMismatchError(ValueError):
    """A result directory holds another outcome than ``methods.toml`` lists for it.

    Attributes:
        method: The method.
        listed: The outcome ``methods.toml`` lists.
        stored: The outcome its result directory holds.
    """

    def __init__(
        self, method: PreconditionerName, listed: OutcomeTable, stored: OutcomeTable
    ) -> None:
        self.method = method
        self.listed = listed
        self.stored = stored
        super().__init__(
            f"method {method!r} is listed {listed.value} but its result holds "
            f"{stored.value}; re-run the report before publishing"
        )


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


@dataclass(frozen=True, slots=True)
class _Artifact:
    """A file to log, at ``directory`` of its run's artifacts (``.`` is the root)."""

    path: Path
    directory: PurePosixPath


@dataclass(frozen=True, slots=True)
class _CompletedMethod:
    """A completed method's run, decoded from its unchanged result directory.

    Attributes:
        listed: Its ``methods.toml`` entry.
        run_name: The report's rendered name of the method.
        record: The run's outcome, params and metrics.
        environment: Where and at which revision the method was timed.
        files: Every file of its result directory.
    """

    listed: ListedCompleted
    run_name: str
    record: CompletedRunRecord
    environment: RuntimeEnvironment
    files: tuple[_Artifact, ...]


@dataclass(frozen=True, slots=True)
class _FailedMethod:
    """A failed method's run, read from its unchanged result directory.

    Attributes:
        listed: Its ``methods.toml`` entry.
        run_name: The report's rendered name of the method.
        failure: Where and why it failed.
        files: Every file of its result directory.
    """

    listed: ListedFailed
    run_name: str
    failure: MethodFailed
    files: tuple[_Artifact, ...]


type _MethodRun = _CompletedMethod | _FailedMethod
"""One listed result as the run it is published as."""


@dataclass(frozen=True, slots=True)
class _ScopeMetrics:
    """A scope's ``metrics.toml``, logged as the metrics of the scope's run."""

    scope: ReportScope
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class _ScopeArtifact:
    """A file of a scope, logged into its scope run's artifacts."""

    scope: ReportScope
    artifact: _Artifact


type _Placement = _ScopeMetrics | _ScopeArtifact
"""Where one file of the report directory goes: the run of the scope that owns it."""


@dataclass(frozen=True, slots=True)
class _SessionStamp:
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


@dataclass(frozen=True, slots=True)
class _ReadReport:
    """Everything a publish logs, read and checked before its first write.

    Attributes:
        outs: The report directory and each result directory, with the md5s they were read at.
    """

    key: CaseConfigKey
    digest: Digest
    methods: tuple[_MethodRun, ...]
    names: RunNames
    placements: tuple[_Placement, ...]
    outs: tuple[LockedOut, ...]


def report_key(directory: Path, checkout: CheckoutRoot) -> CaseConfigKey:
    """The case config a report directory belongs to, read from its place in the checkout.

    Raises:
        NotAReportDirectoryError: ``directory`` is not ``reports/<case>/<config>`` of ``checkout``.
    """
    try:
        parts = directory.resolve().relative_to(checkout.path.resolve()).parts
    except ValueError as error:
        raise NotAReportDirectoryError(directory, checkout) from error
    match parts:
        case (root, case, config) if root == REPORTS_DIRNAME:
            return CaseConfigKey(case, config)
        case _:
            raise NotAReportDirectoryError(directory, checkout)


def publish_report(
    directory: Path,
    checkout: CheckoutRoot,
    open_tracking: Callable[[], PublishTracking],
    started: datetime,
    lock_commit: LockCommit,
    locks: ExperimentLocks,
) -> PublishOutcome:
    """Log the report in ``directory`` and the results it read, unless it is already published.

    A report older than its inputs is `Superseded`, by the locks alone: once the report directory
    is the locked one and the lock records every method it lists, no result is read.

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
    report = _read_report(directory, checkout, locks)
    if isinstance(report, Superseded):
        return report
    stamp = _session_stamp(report, started, lock_commit, locks)
    tracking = open_tracking()
    writer = tracking.writer
    experiment_id = tracking.store.experiment(report.key.experiment_name)
    match tracking.store.published_session(experiment_id, report.digest):
        case str() as session_run_id:
            return AlreadyPublished(session_run_id)
        case None:
            pass
    with _open_session(writer, experiment_id, report, stamp) as session_run_id:
        try:
            _log_session(writer, experiment_id, session_run_id, report, stamp)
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
    )


def _read_report(
    directory: Path, checkout: CheckoutRoot, locks: ExperimentLocks
) -> _ReadReport | Superseded:
    """Read the report and each result it lists, once each is checked.

    Each must be the out the experiment's lock records, and every result still what the report
    read. The report's own md5 comes first, since its ``methods.toml`` says which stages count.
    """
    key = report_key(directory, checkout)
    if not (directory / FIGURE_INDEX_FILE).is_file():
        raise IncompleteReportError(directory)
    report_out = locked_out(
        StageOut(key, whole_stage(REPORT), report_location(key)), locks.experiment
    )
    locked_directory(report_out, checkout.path)
    digest = content_digest(directory)
    entries = read_methods_file(directory / METHODS_FILE)
    results = tuple(
        locked_out(
            StageOut(key, subject_stage(COMPARE, entry.method), entry.path), locks.experiment
        )
        for entry in entries
    )
    outs = (*results, report_out)
    newer = locks.first_newer_input(_stages(outs))
    if newer is not None:
        return Superseded(newer)
    directories = [locked_directory(result, checkout.path) for result in results]
    listed = [
        (entry, result)
        for entry, result in zip(entries, directories, strict=True)
        if not isinstance(entry, ListedMissing)
    ]
    names = read_run_names(directory / RUN_NAMES_FILE, [entry.method for entry, _ in listed])
    methods = tuple(
        _read_result(entry, _unchanged(entry, result), names.methods[entry.method])
        for entry, result in listed
    )
    placements = _placements(directory, names.scopes)
    return _ReadReport(key, digest, methods, names, placements, outs)


def _stages(outs: Iterable[LockedOut]) -> tuple[StageName, ...]:
    return tuple(locked.out.stage for locked in outs)


def _unchanged(listed: ListedResult, directory: Path) -> Path:
    """``directory``, the result of ``listed``, holding the content the report read.

    Raises:
        ResultDigestMismatchError: Its content changed since.
    """
    actual = content_digest(directory)
    if actual != listed.digest:
        raise ResultDigestMismatchError(listed.method, listed.path, listed.digest, actual)
    return directory


def _read_result(listed: ListedResult, directory: Path, run_name: str) -> _MethodRun:
    """The run of an unchanged result: its outcome checked against the listed one, decoded.

    Raises:
        ListedOutcomeMismatchError: The result holds another outcome than ``listed``.
    """
    stored = read_result_directory(ResultDirectory(directory))
    files = tuple(
        _Artifact(
            path, PurePosixPath(METHOD_ARTIFACT_DIR, path.relative_to(directory).parent.as_posix())
        )
        for path in _files(directory)
    )
    match listed:
        case ListedCompleted():
            match stored:
                case CompletedResult():
                    record = completed_run_record(stored, listed)
                    return _CompletedMethod(listed, run_name, record, stored.environment, files)
                case MethodFailed():
                    raise ListedOutcomeMismatchError(
                        listed.method, OutcomeTable.COMPLETED, _stored_outcome(stored)
                    )
                case unreachable:
                    assert_never(unreachable)
        case ListedFailed():
            match stored:
                case MethodFailed():
                    return _FailedMethod(listed, run_name, stored, files)
                case CompletedResult():
                    raise ListedOutcomeMismatchError(
                        listed.method, OutcomeTable.FAILED, _stored_outcome(stored)
                    )
                case unreachable:
                    assert_never(unreachable)
        case unreachable:
            assert_never(unreachable)


def _stored_outcome(stored: StoredResult) -> OutcomeTable:
    match stored:
        case CompletedResult():
            return OutcomeTable.COMPLETED
        case MethodFailed():
            return OutcomeTable.FAILED
        case unreachable:
            assert_never(unreachable)


def _session_stamp(
    report: _ReadReport, started: datetime, lock_commit: LockCommit, locks: ExperimentLocks
) -> _SessionStamp:
    """The session's start, revision, machine, lock commit and its case's lock entries.

    The report already required its completed methods to share one machine, and their
    results are unchanged since, so the first one's machine is every one's.

    Raises:
        NoCompletedMethodError: No result completed.
    """
    completed = [m.environment for m in report.methods if isinstance(m, _CompletedMethod)]
    if not completed:
        raise NoCompletedMethodError
    revision = session_revision(environment.revision for environment in completed)
    return _SessionStamp(
        started, revision, completed[0].machine, lock_commit, locks.recording(_stages(report.outs))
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


def _placements(directory: Path, scopes: Iterable[ReportScope]) -> tuple[_Placement, ...]:
    """Each file of the report directory, placed in the run of the nearest scope holding it.

    The root directory is all matrix sets; a scope's ``metrics.toml`` becomes its run's
    metrics, every other file an artifact at its path below the scope's directory.

    Raises:
        UnknownScopeDirectoryError: A file lies under ``matrix_sets/`` or ``rhs_types/`` of
            no scope ``run_names.toml`` names.
    """
    scope_dirs: dict[PurePosixPath, ReportScope] = {
        ROOT_SCOPE_DIR: AllMatrixSets(),
        **{scope_directory(scope): scope for scope in scopes},
    }
    placements: list[_Placement] = []
    for path in _files(directory):
        relative = PurePosixPath(path.relative_to(directory).as_posix())
        scope_dir = next(parent for parent in relative.parents if parent in scope_dirs)
        within = relative.relative_to(scope_dir)
        if within.parent.parts[:1] in ((MATRIX_SETS_DIR,), (RHS_TYPES_DIR,)):
            raise UnknownScopeDirectoryError(directory, relative)
        scope = scope_dirs[scope_dir]
        if within == PurePosixPath(METRICS_FILE):
            placements.append(_ScopeMetrics(scope, read_metrics_file(path)))
            continue
        placements.append(_ScopeArtifact(scope, _Artifact(path, within.parent)))
    return tuple(placements)


def _files(directory: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in directory.rglob("*") if path.is_file()))


def _open_session(
    writer: RunWriter, experiment_id: str, report: _ReadReport, stamp: _SessionStamp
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


def _log_session(
    writer: RunWriter,
    experiment_id: str,
    session_run_id: str,
    report: _ReadReport,
    stamp: _SessionStamp,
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
    writer: RunWriter, experiment_id: str, session_run_id: str, method: _MethodRun
) -> None:
    """One method run under the session.

    A completed method logs its params, metrics and files; a failed one its failure, as a
    failed run.
    """
    match method:
        case _CompletedMethod(listed=listed, run_name=name, record=record, files=files):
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
        case _FailedMethod(listed=listed, run_name=name, failure=failure, files=files):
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


def _log_artifacts(writer: RunWriter, run_id: str, artifacts: Iterable[_Artifact]) -> None:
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
    report: _ReadReport,
    stamp: _SessionStamp,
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
                case _ScopeMetrics(metrics=metrics):
                    writer.log_metrics(run_id, metrics)
                case _ScopeArtifact(artifact=artifact):
                    _log_artifacts(writer, run_id, (artifact,))
                case unreachable:
                    assert_never(unreachable)
