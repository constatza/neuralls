"""Versioned persistence for canonical benchmark setup and solve events."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final, assert_never, cast

import polars as pl
import pyarrow.parquet as pq
import tomli_w

from neuralls.domain.presentation.methods import (
    DatasetQualifiedMethodPresentation,
    ExecutedMethod,
    MissingMethodPresentationError,
    StandaloneMethodPresentation,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.benchmark_events import (
    MeasuredPeakMemory,
    PeakMemory,
)
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.domain.solver.models.workload import (
    IncompleteWorkloadSummary,
    MethodWorkload,
    MethodWorkloadSummary,
)
from neuralls.domain.solver.reporting.aggregation import summarize_method_workload
from neuralls.domain.solver.reporting.event_frames import (
    CONVERGENCE_SCHEMA,
    PLANNED_SYSTEM_SCHEMA,
    SETUP_EVENT_SCHEMA,
    SOLVE_ATTEMPT_SCHEMA,
    build_convergence_frame,
    build_planned_systems_frame,
    build_setup_frame,
    build_solve_frame,
    decode_planned_systems_frame,
    validate_decoded_convergence_frame,
    validate_decoded_setup_frame,
    validate_decoded_solve_frame,
    validate_setup_solve_frame_links,
)
from neuralls.platform.reporting.offline_cost_codec import encode_fit_stage
from neuralls.platform.storage.facts_codec import (
    decode_dataset_presentation,
    decode_executed_method,
    encode_dataset_presentation,
    encode_executed_method,
)
from neuralls.shared.digest import Digest, Json, canonical_digest, ordered_workload_digest
from neuralls.shared.types import (
    CheckpointEvidence,
    DatasetId,
    InlineFitEvidence,
    MethodDataEvidence,
    NoFitDataEvidence,
)

MEASURED_MEMORY_STATUS = "measured"
"""``[memory] status`` of a summary whose workload peak memory was measured."""

UNKNOWN_MEMORY_STATUS = "unknown"
"""``[memory] status`` of a summary whose workload peak memory is unknown."""


@dataclass(frozen=True, slots=True)
class MethodBenchmarkArtifacts:
    """The one definition of the artifact set a method workload persists.

    The writer, the reuse gate and the run's ``required_artifacts`` tag all derive
    from these names, so they cannot disagree about what a complete method run holds.
    """

    setup_events: Path = Path("setup_events.parquet")
    solve_attempts: Path = Path("solve_attempts.parquet")
    convergence: Path = Path("convergence.parquet")
    planned_systems: Path = Path("planned_systems.parquet")
    summary: Path = Path("summary.toml")
    method_config: Path = Path("method_config.toml")
    presentation: Path = Path("presentation.toml")

    @classmethod
    def file_names(cls) -> tuple[str, ...]:
        """File names of every artifact of a complete method run, in declaration order."""
        return tuple(str(getattr(cls(), field.name)) for field in fields(cls))

    def paths(self) -> tuple[Path, ...]:
        """Relative paths of every artifact."""
        return tuple(getattr(self, field.name) for field in fields(self))


@dataclass(frozen=True, slots=True)
class StoredMethodPresentation:
    """A method's stored presentation and the presentation of each dataset it ran on."""

    method: ExecutedMethod
    datasets: Mapping[DatasetId, DatasetPresentation]
    data_evidence: MethodDataEvidence

    def __post_init__(self) -> None:
        """Keep the stored method label consistent with its resolved data status.

        A method fitted inside the comparison is qualified by its fit dataset and one built
        from the matrix alone stands alone. A trained method is qualified by its training
        dataset when its models share one, and stands alone when they do not.
        """
        match (self.data_evidence, self.method.prepared.configured):
            case (InlineFitEvidence(), DatasetQualifiedMethodPresentation()):
                pass
            case (NoFitDataEvidence(), StandaloneMethodPresentation()):
                pass
            case (CheckpointEvidence(), _):
                pass
            case (InlineFitEvidence(), _):
                raise ValueError("a fitted method requires a fit dataset presentation")
            case _:
                raise ValueError("a method without fit data requires a standalone presentation")


def write_method_benchmark_artifacts(
    workload: MethodWorkload,
    summary: MethodWorkloadSummary,
    root: Path,
    *,
    systems: Sequence[SystemProvenance],
    datasets: Mapping[DatasetId, DatasetPresentation],
) -> MethodBenchmarkArtifacts:
    """Write every artifact of a method workload; the summary is derived from its events.

    ``systems`` carries the solver settings and reference state of each planned system, in
    plan order; ``datasets`` presents each dataset the workload ran on.
    """
    _validate_config_digest(workload.config_digest)
    canonical_summary = summarize_method_workload(
        workload.method,
        workload.planned,
        workload.setup_events,
        workload.solve_attempts,
        workload.workload_peak_memory,
    )
    if canonical_summary != summary:
        raise ValueError("provided method summary does not reconcile with canonical events")
    if tuple(system.tag for system in systems) != workload.planned:
        raise ValueError("system provenance must describe the planned systems, in plan order")

    artifacts = MethodBenchmarkArtifacts()
    root.mkdir(parents=True, exist_ok=True)
    _write_frame(build_setup_frame(workload.setup_events), root / artifacts.setup_events)
    _write_frame(build_solve_frame(workload.solve_attempts), root / artifacts.solve_attempts)
    _write_frame(
        build_convergence_frame(workload.method, workload.diagnostics),
        root / artifacts.convergence,
    )
    _write_frame(build_planned_systems_frame(systems), root / artifacts.planned_systems)
    _write_summary(workload, canonical_summary, root / artifacts.summary)
    # tomli_w rejects None, so unset model fields are dropped rather than written as null.
    (root / artifacts.method_config).write_bytes(
        tomli_w.dumps(_exclude_none(workload.method_config)).encode("utf-8")
    )
    _write_presentation(workload, datasets, root / artifacts.presentation)
    return artifacts


def read_planned_systems(path: Path) -> tuple[SystemProvenance, ...]:
    """Read and validate a planned-systems Parquet artifact."""
    return decode_planned_systems_frame(_read_frame(path, PLANNED_SYSTEM_SCHEMA))


def read_presentation(path: Path) -> StoredMethodPresentation:
    """Read and validate a presentation TOML artifact."""
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    return StoredMethodPresentation(
        method=decode_executed_method(payload["method"]),
        datasets={
            DatasetId(str(entry["id"])): decode_dataset_presentation(entry["presentation"])
            for entry in payload["datasets"]
        },
        data_evidence=_decode_data_evidence(payload["data_origin"]),
    )


def _write_presentation(
    workload: MethodWorkload,
    datasets: Mapping[DatasetId, DatasetPresentation],
    path: Path,
) -> None:
    """Stage the method's presentation with each dataset the workload ran on, as keys and values."""
    ran_on = dict.fromkeys(tag.dataset for tag in workload.planned)
    missing = next((dataset for dataset in ran_on if dataset not in datasets), None)
    if missing is not None:
        raise MissingMethodPresentationError(str(missing))
    payload = {
        "method": encode_executed_method(workload.presentation),
        "data_origin": _encode_data_evidence(workload.data_evidence),
        "datasets": [
            {"id": str(dataset), "presentation": encode_dataset_presentation(datasets[dataset])}
            for dataset in ran_on
        ],
    }
    path.write_bytes(tomli_w.dumps(payload).encode("utf-8"))


def _encode_data_evidence(evidence: MethodDataEvidence) -> dict[str, str]:
    match evidence:
        case NoFitDataEvidence():
            return {"status": "no_fit_data"}
        case InlineFitEvidence():
            return {"status": "inline_fit"}
        case CheckpointEvidence():
            return {"status": "checkpoint"}
        case _ as unreachable:
            assert_never(unreachable)


def _decode_data_evidence(value: object) -> MethodDataEvidence:
    """Reject unknown, incomplete or extra provenance fields at the artifact boundary."""
    if not isinstance(value, dict):
        raise TypeError("data_origin must be a TOML table")
    status = value.get("status")
    if status == "no_fit_data" and set(value) == {"status"}:
        return NoFitDataEvidence()
    if status == "inline_fit" and set(value) == {"status"}:
        return InlineFitEvidence()
    if status == "checkpoint" and set(value) == {"status"}:
        return CheckpointEvidence()
    raise ValueError("invalid data_origin evidence")


METHOD_NAME_KEY: Final = "name"
"""The key of a stored method configuration holding the method's recorded name."""
TRAINED_MODELS_KEY: Final = "trained_models"
"""The key of a stored method configuration holding the checkpoint md5 of each trained model
the method loaded, by assignment. Like the name, it is a fact beside the config's own fields."""


def method_config_digest(config: Mapping[str, Json]) -> Digest:
    """The digest of a method configuration as ``method_config.toml`` stores it.

    Unset fields are dropped first, as the writer drops them, so the digest of the mapping a
    method writes equals the digest of the mapping read back from its ``method_config.toml``:
    a reader recomputes it from the stored file alone.
    """
    return canonical_digest(_exclude_none(config))


def _exclude_none(config: Mapping[str, Json]) -> dict[str, Json]:
    """Recursively remove unset model fields before TOML serialization."""
    return {key: _exclude_none_value(value) for key, value in config.items() if value is not None}


def _exclude_none_value(value: Json) -> Json:
    if isinstance(value, Mapping):
        return _exclude_none(value)
    if isinstance(value, list):
        return [_exclude_none_value(item) for item in value]
    return value


def read_setup_events(path: Path) -> pl.DataFrame:
    """Read and schema-check a setup-event Parquet artifact."""
    frame = _read_frame(path, SETUP_EVENT_SCHEMA)
    validate_decoded_setup_frame(frame)
    _validate_unique_setup_ids(frame)
    return frame


def read_convergence(path: Path) -> pl.DataFrame:
    """Read and validate a per-iteration convergence Parquet artifact."""
    frame = _read_frame(path, CONVERGENCE_SCHEMA)
    validate_decoded_convergence_frame(frame)
    return frame


def read_solve_attempts(path: Path, *, setup_events_path: Path | None = None) -> pl.DataFrame:
    """Read solve attempts and optionally validate each setup-event link."""
    frame = _read_frame(path, SOLVE_ATTEMPT_SCHEMA)
    validate_decoded_solve_frame(frame)
    setup_path = setup_events_path or path.with_name("setup_events.parquet")
    if setup_events_path is not None or setup_path.exists():
        setup_frame = read_setup_events(setup_path)
        validate_setup_solve_frame_links(setup_frame, frame)
    return frame


class BenchmarkSchemaMismatchError(ValueError):
    """A stored event table lacks the schema this code writes: another neuralls version wrote it."""

    def __init__(self, path: Path, found: pl.Schema) -> None:
        self.path = path
        self.found = found
        super().__init__(f"unexpected benchmark event schema in {path}: {found}")


def _write_frame(frame: pl.DataFrame, path: Path) -> None:
    """Write a frame to Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(frame.to_arrow(), path)


def _read_frame(path: Path, schema: dict[str, pl.DataType | type[pl.DataType]]) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pl.read_parquet(path)
    expected = pl.Schema(schema)
    if frame.schema != expected:
        raise BenchmarkSchemaMismatchError(path, frame.schema)
    return frame


def _validate_unique_setup_ids(frame: pl.DataFrame) -> None:
    ids = frame.get_column("setup_event_id").to_list()
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate setup event ID")


def _write_summary(workload: MethodWorkload, summary: MethodWorkloadSummary, path: Path) -> None:
    # The reducer's lifetime peak is intentionally not reconstructed from the
    # setup/solve frame maxima; those frames contain only per-event peaks.
    peak_bytes, peak_status = _memory_fields(summary.workload_peak_memory)
    payload: dict[str, Any] = {
        "method": {
            "name": str(workload.method),
            "config_digest": workload.config_digest,
        },
        "workload": {
            "membership_digest": ordered_workload_digest(
                tuple(str(tag.system_id) for tag in workload.planned)
            ),
            "system_ids": [str(tag.system_id) for tag in workload.planned],
        },
        "counts": {
            "planned_rhs": summary.n_planned_rhs,
            "attempted_rhs": summary.n_attempted_rhs,
            "converged": summary.n_converged,
        },
        "online": {
            "workload_setup_s": summary.workload_setup_s,
            "workload_setup_amortized_s": summary.workload_setup_amortized_s,
            "workload_solve_s": summary.workload_solve_s,
            "workload_online_s": summary.workload_online_s,
            "workload_online_amortized_s": summary.workload_online_amortized_s,
        },
        "memory": {"status": peak_status},
    }
    if peak_bytes is not None:
        memory = cast(dict[str, Any], dict(payload["memory"]))
        memory["peak_bytes"] = peak_bytes
        payload["memory"] = memory
    if isinstance(summary, IncompleteWorkloadSummary):
        counts = cast(dict[str, Any], dict(payload["counts"]))
        counts["missing_system_ids"] = list(summary.missing_system_ids)
        payload["counts"] = counts
    payload["fit"] = encode_fit_stage(workload.offline_fit)
    path.write_bytes(tomli_w.dumps(payload).encode("utf-8"))


def _memory_fields(memory: PeakMemory) -> tuple[int | None, str]:
    if isinstance(memory, MeasuredPeakMemory):
        return memory.bytes, MEASURED_MEMORY_STATUS
    return None, UNKNOWN_MEMORY_STATUS


def _validate_config_digest(digest: Digest) -> None:
    if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
        raise ValueError("config digest must match sha256:<64 lowercase hexadecimal characters>")
