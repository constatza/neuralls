"""``neuralls publish``: log a report directory and the results it read as one MLflow session.

MLflow is written only here. A report directory (``reports/<case>/<config>``) and the result
directories its ``methods.toml`` lists are files the pipeline made; publishing reads them back
and logs them into the experiment ``neuralls/<case>/<config>`` as the tree a compare session
always had: a session run, one child per method result, and a report root under the session
with one nested run per matrix set and RHS type.

Every read and check comes before the first write. Each listed result must still hold the
content the report read (its ``content_digest`` equals the one ``methods.toml`` records), so
the published methods are the ones the published figures were drawn from. A report is
published once: the session carries the report's ``content_digest``, and publishing a report
whose digest a finished session already carries writes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Final, Protocol, assert_never

from mlflow.tracking import MlflowClient

from neuralls.composition.tracking.run_specs import iso_timestamp, root_run_tags, title_tags
from neuralls.domain.presentation.run_names import (
    COMPARISON_SESSION_PHASE,
    REPORT_PHASE,
    SessionPhase,
    SessionRunName,
    session_stage,
)
from neuralls.domain.solver.models.report_scope import AllMatrixSets, ReportScope
from neuralls.domain.solver.reporting.report_levels import level_of_scope
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.method_outcome import MethodFailed, OutcomeTable
from neuralls.platform.reporting.report_sink import (
    METHODS_FILE,
    METRICS_FILE,
    REPORTS_DIRNAME,
    ROOT_SCOPE_DIR,
    ListedMissing,
    ListedResult,
    read_methods_file,
    read_metrics_file,
    scope_directory,
)
from neuralls.platform.reporting.run_names_file import RUN_NAMES_FILE, RunNames, read_run_names
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    NoCompletedMethodError,
    ResultDirectory,
    StoredResult,
    read_result_directory,
)
from neuralls.platform.tracking.method_run import (
    ENVIRONMENT_PARAM_PREFIX,
    METHOD_ARTIFACT_DIR,
    failure_tags,
    method_metrics,
    method_params,
    method_tags,
)
from neuralls.platform.tracking.mlflow import resolve_session_tracking
from neuralls.platform.tracking.publish_store import REPORT_DIGEST_TAG, MlflowPublishStore
from neuralls.platform.tracking.run_names import render_session_run_name
from neuralls.platform.tracking.run_writer import MlflowRunWriter, RunWriter, open_run
from neuralls.platform.tracking.scope_params import scope_params
from neuralls.platform.tracking.scope_run_tree import MlflowRunTree, ScopeRunTree
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.runtime_environment import MachineEnvironment, Unreported, encode_machine
from neuralls.shared.types import PreconditionerName

REVISION_TAG: Final = "neuralls.revision"
"""Session tag holding the revisions its methods ran at, sorted and comma-joined."""

MACHINE_TAG: Final = "neuralls.machine"
"""Session tag holding the host its methods were timed on."""

STARTED_AT_TAG: Final = "started_at"
"""Session tag holding when the publish started, local ISO time."""

REPORT_LEVEL_TAG: Final = "report_level"
"""Tag holding the report level a report run covers."""


@dataclass(frozen=True, slots=True)
class Published:
    """The report was logged as a new session."""

    session_run_id: str


@dataclass(frozen=True, slots=True)
class AlreadyPublished:
    """A finished session already holds the report; nothing was written."""

    session_run_id: str


type PublishOutcome = Published | AlreadyPublished
"""What publishing a report did."""


class PublishStore(Protocol):
    """The tracking store's lookups beside the run writes: experiments and earlier publishes."""

    def experiment(self, name: str) -> str:
        """The id of the experiment ``name``, created if new."""
        ...

    def published_session(self, experiment_id: str, report_digest: Digest) -> str | None:
        """The finished session published from the report of ``report_digest``, if any."""
        ...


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


@dataclass(frozen=True, slots=True)
class _VerifiedResult:
    """A result directory ``methods.toml`` lists, checked unchanged and read back.

    Attributes:
        listed: The entry of ``methods.toml``.
        directory: The result directory.
        stored: What it holds: the completed method or its failure.
        run_name: The name of its run: the report's rendered name of a completed method; a
            failed method has no presentation, so its run is named by its method id.
    """

    listed: ListedResult
    directory: Path
    stored: StoredResult
    run_name: str


@dataclass(frozen=True, slots=True)
class _ScopeMetrics:
    """A scope's ``metrics.toml``, logged as the metrics of the scope's run."""

    scope: ReportScope
    metrics: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class _ScopeArtifact:
    """A file of a scope, logged into ``directory`` of the scope run's artifacts."""

    scope: ReportScope
    path: Path
    directory: str | None


type _Placement = _ScopeMetrics | _ScopeArtifact
"""Where one file of the report directory goes: the run of the scope that owns it."""


@dataclass(frozen=True, slots=True)
class _SessionStamp:
    """When the publish started, and the revisions and the machine its methods ran on."""

    started: datetime
    revisions: tuple[str | Unreported, ...]
    machine: MachineEnvironment

    def run_name(self, phase: SessionPhase) -> str:
        """The name of a root run: its stage, the start and the revision when it is one."""
        match self.revisions:
            case (revision,):
                shown = revision
            case _:
                shown = Unreported.UNKNOWN
        return render_session_run_name(SessionRunName(session_stage(phase), self.started, shown))


@dataclass(frozen=True, slots=True)
class _ReadReport:
    """Everything a publish logs, read and checked before its first write."""

    key: CaseConfigKey
    digest: Digest
    results: tuple[_VerifiedResult, ...]
    names: RunNames
    placements: tuple[_Placement, ...]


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
    store: PublishStore,
    writer: RunWriter,
    started: datetime,
) -> PublishOutcome:
    """Log the report in ``directory`` and the results it read, unless it is already published.

    Raises:
        NotAReportDirectoryError: ``directory`` is not ``reports/<case>/<config>``.
        ResultDigestMismatchError: A listed result changed after the report read it.
        NoCompletedMethodError: The report lists no completed method.
    """
    report = _read_report(directory, checkout)
    stamp = _session_stamp(report.results, started)
    experiment_id = store.experiment(report.key.experiment_name)
    match store.published_session(experiment_id, report.digest):
        case str() as session_run_id:
            return AlreadyPublished(session_run_id)
        case None:
            pass
    with _open_session(writer, experiment_id, report, stamp) as session_run_id:
        writer.log_params(
            session_run_id,
            {
                f"{ENVIRONMENT_PARAM_PREFIX}{key}": value
                for key, value in encode_machine(stamp.machine).items()
            },
        )
        for result in report.results:
            _log_method(writer, experiment_id, session_run_id, result)
        _log_report(writer, experiment_id, session_run_id, report, stamp)
    return Published(session_run_id)


def publish_report_directory(directory: Path, settings: NeurallsSettings) -> PublishOutcome:
    """Publish the report in ``directory`` to this machine's tracking store."""
    store = resolve_session_tracking(settings).store
    client = MlflowClient(tracking_uri=store.uri)
    return publish_report(
        directory,
        find_checkout_root(directory),
        MlflowPublishStore(store, client),
        MlflowRunWriter(client),
        datetime.now(),
    )


def _read_report(directory: Path, checkout: CheckoutRoot) -> _ReadReport:
    """Read the report and each result it lists, checking every result is still what it read."""
    key = report_key(directory, checkout)
    digest = content_digest(directory)
    listed = _listed_results(read_methods_file(directory / METHODS_FILE))
    directories = tuple(_unchanged(entry, checkout) for entry in listed)
    names = read_run_names(directory / RUN_NAMES_FILE)
    results = tuple(
        _read_result(entry, result_dir, names)
        for entry, result_dir in zip(listed, directories, strict=True)
    )
    return _ReadReport(key, digest, results, names, _placements(directory, names.scopes))


def _listed_results(entries: Sequence[ListedResult | ListedMissing]) -> tuple[ListedResult, ...]:
    """The listed methods that have a result directory; a missing one has nothing to publish."""
    found: list[ListedResult] = []
    for entry in entries:
        match entry:
            case ListedResult():
                found.append(entry)
            case ListedMissing():
                pass
            case unreachable:
                assert_never(unreachable)
    return tuple(found)


def _unchanged(listed: ListedResult, checkout: CheckoutRoot) -> Path:
    """The result directory of ``listed``, holding the content the report read.

    Raises:
        ResultDigestMismatchError: Its content changed since.
    """
    directory = checkout.path / listed.path
    actual = content_digest(directory)
    if actual != listed.digest:
        raise ResultDigestMismatchError(listed.method, listed.path, listed.digest, actual)
    return directory


def _read_result(listed: ListedResult, directory: Path, names: RunNames) -> _VerifiedResult:
    stored = read_result_directory(ResultDirectory(directory))
    match stored:
        case CompletedResult():
            run_name = names.methods[listed.method]
        case MethodFailed():
            run_name = str(listed.method)
        case unreachable:
            assert_never(unreachable)
    return _VerifiedResult(listed, directory, stored, run_name)


def _session_stamp(results: Sequence[_VerifiedResult], started: datetime) -> _SessionStamp:
    """The session's start, its methods' revisions and their machine.

    The report already required its completed methods to share one machine, and their
    results are unchanged since, so the first one's machine is every one's.

    Raises:
        NoCompletedMethodError: No result completed.
    """
    completed = [r.stored for r in results if isinstance(r.stored, CompletedResult)]
    if not completed:
        raise NoCompletedMethodError
    revisions = tuple(sorted({result.environment.revision for result in completed}, key=str))
    return _SessionStamp(started, revisions, completed[0].environment.machine)


def _placements(directory: Path, scopes: Iterable[ReportScope]) -> tuple[_Placement, ...]:
    """Each file of the report directory, placed in the run of the nearest scope holding it.

    The root directory is all matrix sets; a scope's ``metrics.toml`` becomes its run's
    metrics, every other file an artifact at its path below the scope's directory.
    """
    scope_dirs: dict[PurePosixPath, ReportScope] = {
        ROOT_SCOPE_DIR: AllMatrixSets(),
        **{scope_directory(scope): scope for scope in scopes},
    }
    placements: list[_Placement] = []
    for path in _files(directory):
        relative = PurePosixPath(path.relative_to(directory).as_posix())
        scope_dir = next(parent for parent in relative.parents if parent in scope_dirs)
        scope = scope_dirs[scope_dir]
        within = relative.relative_to(scope_dir)
        if within == PurePosixPath(METRICS_FILE):
            placements.append(_ScopeMetrics(scope, read_metrics_file(path)))
            continue
        folder = within.parent
        placements.append(
            _ScopeArtifact(scope, path, None if folder == ROOT_SCOPE_DIR else folder.as_posix())
        )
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
        REVISION_TAG: ",".join(str(revision) for revision in stamp.revisions),
        MACHINE_TAG: str(stamp.machine.host),
        STARTED_AT_TAG: iso_timestamp(stamp.started),
    }
    return open_run(writer, experiment_id, stamp.run_name(COMPARISON_SESSION_PHASE), tags)


def _log_method(
    writer: RunWriter, experiment_id: str, session_run_id: str, result: _VerifiedResult
) -> None:
    """One method run under the session.

    A completed method logs its params, metrics and files; a failed one its failure, as a
    failed run.
    """
    match result.stored:
        case CompletedResult() as completed:
            with open_run(
                writer,
                experiment_id,
                result.run_name,
                method_tags(result.listed, OutcomeTable.COMPLETED),
                parent_run_id=session_run_id,
            ) as run_id:
                writer.log_params(run_id, method_params(completed))
                writer.log_metrics(run_id, method_metrics(result.directory, completed))
                _log_result_files(writer, run_id, result.directory)
        case MethodFailed() as failed:
            with open_run(
                writer,
                experiment_id,
                result.run_name,
                {**method_tags(result.listed, OutcomeTable.FAILED), **failure_tags(failed)},
                parent_run_id=session_run_id,
                ended="FAILED",
            ) as run_id:
                _log_result_files(writer, run_id, result.directory)
        case unreachable:
            assert_never(unreachable)


def _log_result_files(writer: RunWriter, run_id: str, directory: Path) -> None:
    """Every file of a result directory, at its path below ``method_workload/``."""
    for path in _files(directory):
        folder = PurePosixPath(METHOD_ARTIFACT_DIR) / path.relative_to(directory).parent.as_posix()
        writer.log_artifact(run_id, path, folder.as_posix())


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
        REPORT_LEVEL_TAG: level_of_scope(root).value,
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
                case _ScopeArtifact(path=path, directory=folder):
                    writer.log_artifact(run_id, path, folder)
                case unreachable:
                    assert_never(unreachable)
