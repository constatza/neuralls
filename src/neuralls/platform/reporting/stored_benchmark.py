"""The validated, typed view of stored compare method artifacts.

This is the only boundary a report reads through: a malformed or inconsistent artifact set is
rejected here, so downstream code operates on validated types and never on raw files. Each
method is read from its result directory (``ResultDirectory``), which also records its outcome
and environment; ``read_stored_benchmark`` then checks that the completed methods compare like
with like: the same planned systems, timed on the same machine.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, assert_never

import polars as pl

from neuralls.domain.presentation.methods import ExecutedMethod, PreparedMethodPresentation
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.benchmark_events import (
    MeasuredPeakMemory,
    PeakMemory,
    UnknownPeakMemory,
)
from neuralls.domain.solver.models.cost import FitStage, GenerationCost, OfflineStages
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    parse_preconditioner_config,
)
from neuralls.platform.reporting.benchmark_events import (
    MEASURED_MEMORY_STATUS,
    METHOD_NAME_KEY,
    TRAINED_MODELS_KEY,
    UNKNOWN_MEMORY_STATUS,
    MethodBenchmarkArtifacts,
    method_config_digest,
    read_convergence,
    read_planned_systems,
    read_presentation,
    read_setup_events,
    read_solve_attempts,
)
from neuralls.platform.reporting.method_outcome import (
    MethodCompleted,
    MethodFailed,
    decode_outcome,
)
from neuralls.platform.reporting.offline_cost_codec import decode_fit_stage
from neuralls.platform.reporting.result_directory import (
    ENVIRONMENT_FILE,
    OUTCOME_FILE,
    ConfigDigestMismatchError,
    MeasuredAt,
    ResultSource,
    decode_result_environment,
)
from neuralls.shared.digest import Digest, parse_digest
from neuralls.shared.runtime_environment import (
    MachineEnvironment,
    RuntimeEnvironment,
)
from neuralls.shared.types import DatasetId, PreconditionerName


@dataclass(frozen=True, slots=True)
class ResultDirectory:
    """A compare method's result directory, as ``FileBenchmarkMethodSink`` writes it."""

    path: Path


@dataclass(frozen=True, slots=True)
class MethodResult:
    """One method's stored workload: its identity, planned systems and raw event tables.

    Attributes:
        name: The method's result identifier.
        config_digest: Digest of the method configuration, as recorded in its summary.
        config: The method configuration as persisted. Checkpoint and dataset inputs hold
            content digests, not the paths used at compute time; it serves plot-style
            derivation, never a rebuild.
        presentation: The method's scientific presentation with its realized facts.
        fit: The fit of the method's coarse space, as measured when it ran; paid once per
            method, not per workload.
        systems: Every planned system with its solver settings, in plan order.
        setup_events: Setup-event table.
        solve_attempts: Solve-attempt table, linked to ``setup_events``.
        convergence: Per-iteration convergence table.
    """

    name: PreconditionerName
    config_digest: Digest
    config: PreconditionerConfig
    presentation: ExecutedMethod
    fit: FitStage
    systems: tuple[SystemProvenance, ...]
    setup_events: pl.DataFrame
    solve_attempts: pl.DataFrame
    convergence: pl.DataFrame


@dataclass(frozen=True, slots=True)
class StoredMethod(MethodResult):
    """A completed method as a report draws it: its workload, its source and its offline cost.

    Attributes:
        source: Where its result lies, the digest of what the report read, and its revision.
        generation: The share of its fit dataset's generation that its fit read, charged by
            the report from the dataset timings.
    """

    source: ResultSource
    generation: GenerationCost

    @property
    def offline(self) -> OfflineStages:
        """Generation and fit, the method's one-off cost beside every workload."""
        return OfflineStages(generation=self.generation, fit=self.fit)


@dataclass(frozen=True, slots=True)
class WorkloadTotals:
    """A completed method's counts, workload sums and peak memory, as its ``summary.toml`` holds.

    Attributes:
        n_planned_rhs: Systems the method planned.
        n_attempted_rhs: Systems it attempted to solve.
        n_converged: Systems whose solve converged.
        workload_setup_s: Setup seconds over the workload.
        workload_setup_amortized_s: Setup seconds, each shared setup split among its systems.
        workload_solve_s: Solve seconds over the workload.
        workload_online_s: Setup plus solve seconds.
        workload_online_amortized_s: Amortized setup plus solve seconds.
        peak_memory: The workload's peak memory, measured or explicitly unknown.
    """

    n_planned_rhs: int
    n_attempted_rhs: int
    n_converged: int
    workload_setup_s: float
    workload_setup_amortized_s: float
    workload_solve_s: float
    workload_online_s: float
    workload_online_amortized_s: float
    peak_memory: PeakMemory


@dataclass(frozen=True, slots=True)
class CompletedResult:
    """A completed method's result directory: its workload, totals, datasets and environment.

    Attributes:
        method: The method's validated workload artifacts.
        totals: Its counts, workload sums and peak memory, from its summary.
        datasets: The presentation of each dataset the method ran on.
        environment: The execution environment the method was timed in.
        measured_at: When the method's measurement started.
    """

    method: MethodResult
    totals: WorkloadTotals
    datasets: Mapping[DatasetId, DatasetPresentation]
    environment: RuntimeEnvironment
    measured_at: MeasuredAt


type StoredResult = CompletedResult | MethodFailed
"""A result directory read back: the completed method, or where and why it failed."""


@dataclass(frozen=True, slots=True)
class StoredBenchmark:
    """Every completed method of a report, the datasets they ran on and their one machine."""

    methods: tuple[StoredMethod, ...]
    datasets: Mapping[DatasetId, DatasetPresentation]
    machine: MachineEnvironment


@dataclass(frozen=True, slots=True)
class ReadCompleted:
    """A completed result as the report read it.

    Attributes:
        result: The validated result directory.
        path: The result directory, relative to the checkout.
        digest: The `content_digest` of the result directory.
        generation: The generation share the report charges the method's fit.
    """

    result: CompletedResult
    path: PurePosixPath
    digest: Digest
    generation: GenerationCost

    @property
    def method(self) -> PreconditionerName:
        """The method whose result this is."""
        return self.result.method.name


@dataclass(frozen=True, slots=True)
class ReadFailed:
    """A result recording the method's failure, as the report read it.

    Attributes:
        failure: Where and why the method stopped.
        path: The result directory, relative to the checkout.
        digest: The `content_digest` of the result directory.
        presentation: The method as its compare unit would have presented it, described from
            the case's configuration: a failed result stores no presentation, and its run
            is still named by one.
    """

    failure: MethodFailed
    path: PurePosixPath
    digest: Digest
    presentation: PreparedMethodPresentation

    @property
    def method(self) -> PreconditionerName:
        """The method whose result this is."""
        return self.failure.context.method


@dataclass(frozen=True, slots=True)
class ResultMissing:
    """A method of the report with no result directory: its compare stage never ran.

    Attributes:
        method: The method.
        path: Where its result directory would lie, relative to the checkout.
    """

    method: PreconditionerName
    path: PurePosixPath


type ReadOutcome = ReadCompleted | ReadFailed | ResultMissing
"""One method of a report as its result directory was found: completed, failed or missing."""


class IncompleteResultError(ValueError):
    """A result directory without ``outcome.toml``: the run that wrote it never finished.

    Attributes:
        directory: The result directory.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        super().__init__(
            f"result directory '{directory}' has no {OUTCOME_FILE}: its compare run did not "
            "finish; re-run compare for the method"
        )


class NoCompletedMethodError(ValueError):
    """A report has no completed method to draw."""

    def __init__(self) -> None:
        super().__init__("a report needs at least one completed method")


class PlannedSystemsMismatchError(ValueError):
    """Two methods of a report planned different systems, so their results do not pair.

    Attributes:
        first: The method whose planned systems the others are checked against.
        other: The method that planned other systems.
    """

    def __init__(self, first: PreconditionerName, other: PreconditionerName) -> None:
        self.first = first
        self.other = other
        super().__init__(
            f"methods {first!r} and {other!r} planned different systems; re-run compare for both"
        )


class MachineMismatchError(ValueError):
    """Two methods of a report were timed on different machines or library builds.

    Attributes:
        first: The method whose machine the others are checked against.
        other: The method timed elsewhere.
        first_machine: The machine of ``first``.
        other_machine: The machine of ``other``.
    """

    def __init__(
        self,
        first: PreconditionerName,
        other: PreconditionerName,
        first_machine: MachineEnvironment,
        other_machine: MachineEnvironment,
    ) -> None:
        self.first = first
        self.other = other
        self.first_machine = first_machine
        self.other_machine = other_machine
        super().__init__(
            f"methods {first!r} and {other!r} were timed on different machines "
            f"({first_machine} and {other_machine}); time both on one machine"
        )


def read_result_directory(source: ResultDirectory) -> StoredResult:
    """Read a method's result directory: its failure, or its validated completed workload.

    A completed method's summary must record the digest of its stored configuration
    (``ConfigDigestMismatchError`` otherwise), so a configuration edited or copied from another
    method after the run is rejected.

    Raises:
        IncompleteResultError: The directory has no ``outcome.toml``.
        ConfigDigestMismatchError: The summary's digest is not that of the stored configuration.
    """
    directory = source.path
    outcome_path = directory / OUTCOME_FILE
    if not outcome_path.is_file():
        raise IncompleteResultError(directory)
    match decode_outcome(_load_toml(outcome_path)):
        case MethodFailed() as failed:
            return failed
        case MethodCompleted():
            pass
        case unreachable:
            assert_never(unreachable)
    method, totals, datasets = _read_method(directory)
    recomputed = method_config_digest(
        _load_toml(directory / MethodBenchmarkArtifacts().method_config)
    )
    if method.config_digest != recomputed:
        raise ConfigDigestMismatchError(directory, method.config_digest, recomputed)
    environment, measured_at = decode_result_environment(
        _string_fields(_load_toml(directory / ENVIRONMENT_FILE))
    )
    return CompletedResult(
        method=method,
        totals=totals,
        datasets=datasets,
        environment=environment,
        measured_at=measured_at,
    )


def _load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _string_fields(payload: Mapping[str, object]) -> dict[str, str]:
    """The environment's fields, each of which the codec stores as a string."""
    if not all(isinstance(value, str) for value in payload.values()):
        raise ValueError("every environment field must be a string")
    return {key: str(value) for key, value in payload.items()}


def _read_method(
    directory: Path,
) -> tuple[MethodResult, WorkloadTotals, Mapping[DatasetId, DatasetPresentation]]:
    """Read and cross-validate the workload artifacts of one method in ``directory``."""
    artifacts = MethodBenchmarkArtifacts()
    setup_path = directory / artifacts.setup_events
    stored_config = _load_toml(directory / artifacts.method_config)
    # The stored config holds input digests in place of paths, so a name derived from an
    # input path (a POD fit dataset) is read as recorded, never re-derived from it; the
    # recorded name and the trained models' md5s are metadata beside the config's own
    # fields, not among them.
    name = PreconditionerName(str(stored_config.pop(METHOD_NAME_KEY)))
    stored_config.pop(TRAINED_MODELS_KEY, None)
    config = parse_preconditioner_config(stored_config)
    stored = read_presentation(directory / artifacts.presentation)
    systems = read_planned_systems(directory / artifacts.planned_systems)
    setup_events = read_setup_events(setup_path)
    solve_attempts = read_solve_attempts(
        directory / artifacts.solve_attempts, setup_events_path=setup_path
    )
    convergence = read_convergence(directory / artifacts.convergence)

    summary = _load_toml(directory / artifacts.summary)
    if summary["method"]["name"] != str(name):
        raise ValueError(f"summary in {directory} does not belong to method {name}")
    if stored.method.prepared.method_id != name:
        raise ValueError(f"presentation in {directory} does not belong to method {name}")
    if {system.tag.dataset for system in systems} != set(stored.datasets):
        raise ValueError(f"dataset presentations in {directory} do not match its planned systems")
    planned_ids = {str(system.tag.system_id) for system in systems}
    for table, frame in (("solve attempts", solve_attempts), ("convergence", convergence)):
        if not set(frame.get_column("system_id").to_list()) <= planned_ids:
            raise ValueError(f"{table} in {directory} cover systems that were not planned")
    for table, frame in (
        ("setup events", setup_events),
        ("solve attempts", solve_attempts),
        ("convergence", convergence),
    ):
        if {str(value) for value in frame.get_column("method").to_list()} - {str(name)}:
            raise ValueError(f"{table} in {directory} belong to another method")
    method = MethodResult(
        name=name,
        config_digest=parse_digest(str(summary["method"]["config_digest"])),
        config=config,
        presentation=stored.method,
        fit=decode_fit_stage(summary.get("fit")),
        systems=systems,
        setup_events=setup_events,
        solve_attempts=solve_attempts,
        convergence=convergence,
    )
    return method, _decode_totals(summary), stored.datasets


def _decode_totals(summary: Mapping[str, Any]) -> WorkloadTotals:
    """The counts, workload sums and peak memory of a summary.

    Raises:
        TypeError: A table is missing, or a count or a sum is not a number of its kind.
        ValueError: The memory status is unknown.
    """
    counts = _summary_table(summary, "counts")
    online = _summary_table(summary, "online")
    memory = _summary_table(summary, "memory")
    return WorkloadTotals(
        n_planned_rhs=_count(counts, "planned_rhs"),
        n_attempted_rhs=_count(counts, "attempted_rhs"),
        n_converged=_count(counts, "converged"),
        workload_setup_s=_seconds(online, "workload_setup_s"),
        workload_setup_amortized_s=_seconds(online, "workload_setup_amortized_s"),
        workload_solve_s=_seconds(online, "workload_solve_s"),
        workload_online_s=_seconds(online, "workload_online_s"),
        workload_online_amortized_s=_seconds(online, "workload_online_amortized_s"),
        peak_memory=_peak_memory(memory),
    )


def _summary_table(summary: Mapping[str, Any], name: str) -> Mapping[str, object]:
    table = summary.get(name)
    if not isinstance(table, dict):
        raise TypeError(f"summary [{name}] must be a table")
    return table


def _count(table: Mapping[str, object], key: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"summary count {key} must be an integer")
    return value


def _seconds(table: Mapping[str, object], key: str) -> float:
    value = table.get(key)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"summary sum {key} must be a number")
    return float(value)


def _peak_memory(memory: Mapping[str, object]) -> PeakMemory:
    match memory.get("status"):
        case status if status == MEASURED_MEMORY_STATUS:
            return MeasuredPeakMemory(_count(memory, "peak_bytes"))
        case status if status == UNKNOWN_MEMORY_STATUS:
            return UnknownPeakMemory()
        case status:
            raise ValueError(f"summary memory status must be measured or unknown, got {status!r}")


def read_stored_benchmark(reads: Sequence[ReadOutcome]) -> StoredBenchmark:
    """Check that the completed results among ``reads`` compare like with like, and join them.

    Raises:
        NoCompletedMethodError: None of ``reads`` completed.
        ValueError: A method is read twice, or two methods present one dataset differently.
        PlannedSystemsMismatchError: Two methods planned different systems.
        MachineMismatchError: Two methods were timed on different machines.
    """
    results = [read for read in reads if isinstance(read, ReadCompleted)]
    if not results:
        raise NoCompletedMethodError
    first = results[0].result
    methods: dict[PreconditionerName, StoredMethod] = {}
    datasets: dict[DatasetId, DatasetPresentation] = {}
    for read in results:
        method = read.result.method
        if method.name in methods:
            raise ValueError(f"method {method.name} is stored more than once")
        if method.systems != first.method.systems:
            raise PlannedSystemsMismatchError(first.method.name, method.name)
        machine = read.result.environment.machine
        if machine != first.environment.machine:
            raise MachineMismatchError(
                first.method.name, method.name, first.environment.machine, machine
            )
        for dataset, presentation in read.result.datasets.items():
            if datasets.setdefault(dataset, presentation) != presentation:
                raise ValueError(f"methods present dataset {dataset} differently")
        methods[method.name] = StoredMethod(
            name=method.name,
            config_digest=method.config_digest,
            config=method.config,
            presentation=method.presentation,
            fit=method.fit,
            systems=method.systems,
            setup_events=method.setup_events,
            solve_attempts=method.solve_attempts,
            convergence=method.convergence,
            source=ResultSource(read.path, read.digest, read.result.environment.revision),
            generation=read.generation,
        )
    return StoredBenchmark(
        methods=tuple(methods.values()), datasets=datasets, machine=first.environment.machine
    )
