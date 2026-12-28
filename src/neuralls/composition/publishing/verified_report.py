"""A report directory and the results it lists, read and checked before anything is logged.

Only what DVC recorded is published: the report directory and each listed result directory must
have the md5 the experiment's ``dvc.lock`` records for that out, so neither a file edited by hand
nor a result written outside DVC is logged as a stage's. A report older than its inputs is
`Superseded`: the locks show that a compare stage or a data stage ran again after the report, or a
listed result, read its out. So is one that lists other methods than the experiment's ``dvc.yaml``
has a compare stage for.

The report must be complete (its ``figure_index.toml``, written last, is there), each listed result
must still hold the content the report read (its ``content_digest`` equals the one ``methods.toml``
records) and the outcome it listed, and every params, metrics and file list a run logs is decoded
here. So the published methods are the ones the published figures were drawn from.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import assert_never

from neuralls.composition.publishing.locked_outs import (
    LockedOut,
    StageOut,
    locked_directory,
    locked_out,
)
from neuralls.domain.pipeline.lock import ExperimentLocks, NewerInput
from neuralls.domain.pipeline.operation import COMPARE, REPORT
from neuralls.domain.pipeline.stage import StageName
from neuralls.domain.solver.models.report_scope import AllMatrixSets, ReportScope
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.pipeline_files import (
    is_subject_stage,
    subject_stage,
    whole_stage,
)
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.methods_file import (
    METHODS_FILE,
    ListedCompleted,
    ListedFailed,
    ListedMissing,
    ListedResult,
    read_methods_file,
)
from neuralls.platform.reporting.metrics_file import METRICS_FILE, read_metrics_file
from neuralls.platform.reporting.report_layout import (
    MATRIX_SETS_DIR,
    REPORTS_DIRNAME,
    RHS_TYPES_DIR,
    ROOT_SCOPE_DIR,
    report_location,
    scope_directory,
)
from neuralls.platform.reporting.result_envelope import OutcomeTable
from neuralls.platform.reporting.run_names_file import RUN_NAMES_FILE, RunNames, read_run_names
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    ResultDirectory,
    StoredResult,
    read_result_directory,
)
from neuralls.platform.tracking.method_run import (
    METHOD_ARTIFACT_DIR,
    CompletedRunRecord,
    completed_run_record,
)
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.runtime_environment import (
    RuntimeEnvironment,
)
from neuralls.shared.types import PreconditionerName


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


@dataclass(frozen=True, slots=True)
class RemovedStage:
    """A stage whose out the report lists and which the experiment's ``dvc.yaml`` has no more.

    Its method was taken out of the case, so nothing writes or fetches its result again.
    """

    stage: StageName


@dataclass(frozen=True, slots=True)
class AddedStage:
    """A compare stage of the experiment's ``dvc.yaml`` whose method the report does not list.

    Its method was added to the case after the report was written.
    """

    stage: StageName


@dataclass(frozen=True, slots=True)
class Superseded:
    """The experiment moved on after the report was written; nothing was logged.

    Retiming a case, a report that failed, a rebuilt dataset and a method taken out of the case or
    added to it all leave the checkout so until the report runs again, so this is a state to pass
    over and not an error.

    Attributes:
        by: The first listed method's stage that is gone, else the first compare stage the report
            does not list, else the first input of the report, or of a result it lists, that was
            written again.
    """

    by: NewerInput | RemovedStage | AddedStage

    def reason(self) -> str:
        """What moved on, as a clause of a log line."""
        match self.by:
            case NewerInput(reader=reader, writer=writer, path=path):
                return f"stage '{writer.value}' wrote '{path}' again after '{reader.value}' read it"
            case RemovedStage(stage=stage):
                return (
                    f"it lists the result of '{stage.value}', a stage its experiment no longer has"
                )
            case AddedStage(stage=stage):
                return f"it does not list the result of '{stage.value}', a stage of its experiment"
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class Artifact:
    """A file to log, at ``directory`` of its run's artifacts (``.`` is the root)."""

    path: Path
    directory: PurePosixPath


@dataclass(frozen=True, slots=True)
class CompletedMethod:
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
    files: tuple[Artifact, ...]


@dataclass(frozen=True, slots=True)
class FailedMethod:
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
    files: tuple[Artifact, ...]


type MethodRun = CompletedMethod | FailedMethod
"""One listed result as the run it is published as."""


@dataclass(frozen=True, slots=True)
class ScopeMetrics:
    """A scope's ``metrics.toml``, logged as the metrics of the scope's run."""

    scope: ReportScope
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class ScopeArtifact:
    """A file of a scope, logged into its scope run's artifacts."""

    scope: ReportScope
    artifact: Artifact


type Placement = ScopeMetrics | ScopeArtifact
"""Where one file of the report directory goes: the run of the scope that owns it."""


@dataclass(frozen=True, slots=True)
class VerifiedReport:
    """Everything a publish logs, read and checked before its first write.

    Attributes:
        outs: The report directory and each result directory, with the md5s they were read at.
    """

    key: CaseConfigKey
    digest: Digest
    methods: tuple[MethodRun, ...]
    names: RunNames
    placements: tuple[Placement, ...]
    outs: tuple[LockedOut, ...]

    @property
    def stages(self) -> tuple[StageName, ...]:
        """The stages that wrote `outs`."""
        return tuple(locked.out.stage for locked in self.outs)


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


def verified_report(
    directory: Path,
    checkout: CheckoutRoot,
    locks: ExperimentLocks,
    rendered: Collection[StageName],
) -> VerifiedReport | Superseded:
    """Read the report and each result it lists, once each is checked.

    Each must be the out the experiment's lock records, and every result still what the report
    read. The report's own md5 comes first, since its ``methods.toml`` says which stages count, and
    the stages removed and added since second, since neither the lock entry nor the result of
    one need be there.
    """
    key = report_key(directory, checkout)
    if not (directory / FIGURE_INDEX_FILE).is_file():
        raise IncompleteReportError(directory)
    report_out = locked_out(
        StageOut(key, whole_stage(REPORT), report_location(key)), locks.experiment
    )
    locked_directory(report_out, checkout.path)
    digest = content_digest(directory)
    entries = read_methods_file(directory / METHODS_FILE).methods
    listed_outs = [
        StageOut(key, subject_stage(COMPARE, entry.method), entry.path) for entry in entries
    ]
    for out in listed_outs:
        if out.stage not in rendered:
            return Superseded(RemovedStage(out.stage))
    compared = {stage for stage in rendered if is_subject_stage(stage, COMPARE)}
    added = sorted(compared - {out.stage for out in listed_outs}, key=lambda stage: stage.value)
    if added:
        return Superseded(AddedStage(added[0]))
    results = tuple(locked_out(out, locks.experiment) for out in listed_outs)
    outs = (*results, report_out)
    newer = locks.first_newer_input(out.out.stage for out in outs)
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
    return VerifiedReport(key, digest, methods, names, placements, outs)


def _unchanged(listed: ListedResult, directory: Path) -> Path:
    """``directory``, the result of ``listed``, holding the content the report read.

    Raises:
        ResultDigestMismatchError: Its content changed since.
    """
    actual = content_digest(directory)
    if actual != listed.digest:
        raise ResultDigestMismatchError(listed.method, listed.path, listed.digest, actual)
    return directory


def _read_result(listed: ListedResult, directory: Path, run_name: str) -> MethodRun:
    """The run of an unchanged result: its outcome checked against the listed one, decoded.

    Raises:
        ListedOutcomeMismatchError: The result holds another outcome than ``listed``.
    """
    stored = read_result_directory(ResultDirectory(directory))
    files = tuple(
        Artifact(
            path, PurePosixPath(METHOD_ARTIFACT_DIR, path.relative_to(directory).parent.as_posix())
        )
        for path in _files(directory)
    )
    match listed:
        case ListedCompleted():
            match stored:
                case CompletedResult():
                    record = completed_run_record(stored, listed)
                    return CompletedMethod(listed, run_name, record, stored.environment, files)
                case MethodFailed():
                    raise ListedOutcomeMismatchError(
                        listed.method, OutcomeTable.COMPLETED, _stored_outcome(stored)
                    )
                case unreachable:
                    assert_never(unreachable)
        case ListedFailed():
            match stored:
                case MethodFailed():
                    return FailedMethod(listed, run_name, stored, files)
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


def _placements(directory: Path, scopes: Iterable[ReportScope]) -> tuple[Placement, ...]:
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
    placements: list[Placement] = []
    for path in _files(directory):
        relative = PurePosixPath(path.relative_to(directory).as_posix())
        scope_dir = next(parent for parent in relative.parents if parent in scope_dirs)
        within = relative.relative_to(scope_dir)
        if within.parent.parts[:1] in ((MATRIX_SETS_DIR,), (RHS_TYPES_DIR,)):
            raise UnknownScopeDirectoryError(directory, relative)
        scope = scope_dirs[scope_dir]
        if within == PurePosixPath(METRICS_FILE):
            placements.append(ScopeMetrics(scope, read_metrics_file(path)))
            continue
        placements.append(ScopeArtifact(scope, Artifact(path, within.parent)))
    return tuple(placements)


def _files(directory: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in directory.rglob("*") if path.is_file()))
