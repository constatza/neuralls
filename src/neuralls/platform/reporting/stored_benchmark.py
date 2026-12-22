"""The validated, typed view of stored compare method artifacts.

This is the only boundary a report reads through: a malformed or inconsistent artifact set is
rejected here, so downstream code operates on validated types and never on raw files. Methods
are read from a compare session's downloaded method runs (``MethodDirectory``) or from a
method's result directory (``ResultDirectory``), which also records its outcome and
environment.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, assert_never

import polars as pl

from neuralls.domain.presentation.methods import ExecutedMethod
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.cost import OfflineStages
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    parse_preconditioner_config,
)
from neuralls.platform.reporting.benchmark_events import (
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
from neuralls.platform.reporting.offline_cost_codec import decode_offline_cost
from neuralls.platform.reporting.result_directory import (
    ENVIRONMENT_FILE,
    OUTCOME_FILE,
    ConfigDigestMismatchError,
)
from neuralls.shared.runtime_environment import RuntimeEnvironment, decode_environment
from neuralls.shared.types import DatasetId, PreconditionerName, RunId


@dataclass(frozen=True, slots=True)
class MethodDirectory:
    """A downloaded method artifact directory and the MLflow run it was logged in.

    ``config_digest`` is the digest the run was tagged with; the stored summary must agree, so
    artifacts copied from or overwritten by another run are rejected.
    """

    run_id: RunId
    path: Path
    config_digest: str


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
        offline: The generation and fit cost of the method's artifact, as recorded when it
            ran; paid once per artifact, not per workload.
        systems: Every planned system with its solver settings, in plan order.
        setup_events: Setup-event table.
        solve_attempts: Solve-attempt table, linked to ``setup_events``.
        convergence: Per-iteration convergence table.
    """

    name: PreconditionerName
    config_digest: str
    config: PreconditionerConfig
    presentation: ExecutedMethod
    offline: OfflineStages
    systems: tuple[SystemProvenance, ...]
    setup_events: pl.DataFrame
    solve_attempts: pl.DataFrame
    convergence: pl.DataFrame


@dataclass(frozen=True, slots=True)
class StoredMethod(MethodResult):
    """A method read from a compare session, with the method child run it was logged in."""

    run_id: RunId


@dataclass(frozen=True, slots=True)
class CompletedResult:
    """A completed method's result directory: its workload, datasets and environment.

    Attributes:
        method: The method's validated workload artifacts.
        datasets: The presentation of each dataset the method ran on.
        environment: The execution environment the method was timed in.
    """

    method: MethodResult
    datasets: Mapping[DatasetId, DatasetPresentation]
    environment: RuntimeEnvironment


type StoredResult = CompletedResult | MethodFailed
"""A result directory read back: the completed method, or where and why it failed."""


@dataclass(frozen=True, slots=True)
class StoredBenchmark:
    """Every method of one compare session, with the presentation of each dataset they ran on."""

    methods: tuple[StoredMethod, ...]
    datasets: Mapping[DatasetId, DatasetPresentation]


def read_stored_method(
    source: MethodDirectory,
) -> tuple[StoredMethod, Mapping[DatasetId, DatasetPresentation]]:
    """Read and cross-validate one method run's downloaded artifact directory.

    Returns the method and the presentations of the datasets it ran on.
    """
    method, datasets = _read_method(source.path)
    if method.config_digest != source.config_digest:
        raise ValueError(
            f"summary in {source.path} does not match the digest of run {source.run_id}"
        )
    shared = {field.name: getattr(method, field.name) for field in fields(MethodResult)}
    return StoredMethod(run_id=source.run_id, **shared), datasets


def read_result_directory(source: ResultDirectory) -> StoredResult:
    """Read a method's result directory: its failure, or its validated completed workload.

    A completed method's summary must record the digest of its stored configuration
    (``ConfigDigestMismatchError`` otherwise), so a configuration edited or copied from another
    method after the run is rejected.
    """
    directory = source.path
    match decode_outcome(_load_toml(directory / OUTCOME_FILE)):
        case MethodFailed() as failed:
            return failed
        case MethodCompleted():
            pass
        case unreachable:
            assert_never(unreachable)
    method, datasets = _read_method(directory)
    recomputed = method_config_digest(
        _load_toml(directory / MethodBenchmarkArtifacts().method_config)
    )
    if method.config_digest != recomputed:
        raise ConfigDigestMismatchError(directory, method.config_digest, recomputed)
    return CompletedResult(
        method=method,
        datasets=datasets,
        environment=decode_environment(_string_fields(_load_toml(directory / ENVIRONMENT_FILE))),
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
) -> tuple[MethodResult, Mapping[DatasetId, DatasetPresentation]]:
    """Read and cross-validate the workload artifacts of one method in ``directory``."""
    artifacts = MethodBenchmarkArtifacts()
    setup_path = directory / artifacts.setup_events
    stored_config = _load_toml(directory / artifacts.method_config)
    # The stored config holds input digests in place of paths, so a name derived from an
    # input path (a POD fit dataset) is read as recorded, never re-derived from it; the
    # recorded name is metadata beside the config's own fields, not one of them.
    name = PreconditionerName(str(stored_config.pop("name")))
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
        config_digest=str(summary["method"]["config_digest"]),
        config=config,
        presentation=stored.method,
        offline=decode_offline_cost(summary.get("offline")),
        systems=systems,
        setup_events=setup_events,
        solve_attempts=solve_attempts,
        convergence=convergence,
    )
    return method, stored.datasets


def read_stored_benchmark(directories: Sequence[MethodDirectory]) -> StoredBenchmark:
    """Read the artifact directory of every method of a session into one validated benchmark."""
    if not directories:
        raise ValueError("a stored benchmark needs at least one method")
    methods: dict[PreconditionerName, StoredMethod] = {}
    datasets: dict[DatasetId, DatasetPresentation] = {}
    for directory in directories:
        method, method_datasets = read_stored_method(directory)
        if method.name in methods:
            raise ValueError(f"method {method.name} is stored more than once")
        methods[method.name] = method
        for dataset, presentation in method_datasets.items():
            if datasets.setdefault(dataset, presentation) != presentation:
                raise ValueError(f"methods present dataset {dataset} differently")
    return StoredBenchmark(methods=tuple(methods.values()), datasets=datasets)
