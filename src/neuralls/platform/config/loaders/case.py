"""Read and validate a case config, its sets and sweeps expanded and its dataset ids filled in."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from neuralls.platform.config.context import ConfigContext, anchor
from neuralls.platform.config.loaders.config_sets import expand_config_sets
from neuralls.platform.config.loaders.dataset import read_dataset_source
from neuralls.platform.config.loaders.toml_file import RawConfigReader, load_raw_toml
from neuralls.platform.config.models.dataset_source import (
    DATASET_SOURCE_KEYS,
    DatasetSource,
    SweepMember,
    parse_dataset_source,
    sweep_value,
)
from neuralls.platform.config.models.experiments import CaseConfig, ComparisonSweepEntry
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.sweep_expansion import sweep_member_raw

_DATASET_SWEEP_KEYS = frozenset({"label", "sweep", "values"})


def _declared_dataset_id(dataset_raw: Mapping[str, Any], source: DatasetSource) -> str:
    """The `id` a dataset config declares: the id of its `[[datasets]]` entry."""
    dataset_id = dataset_raw.get("id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError(f"The dataset config of {source} declares no 'id'.")
    return dataset_id


def _dataset_entry(
    entry: dict[str, Any], ctx: ConfigContext, read_dataset_config: RawConfigReader
) -> dict[str, Any]:
    """One `[[datasets]]` entry with its source parsed and its config's id filled in."""
    if "id" in entry:
        raise ValueError(
            f"[[datasets]] entry {entry} sets 'id': a dataset's id is the one its config declares."
        )
    source_keys = {key: value for key, value in entry.items() if key in DATASET_SOURCE_KEYS}
    source = parse_dataset_source(source_keys, ctx)
    dataset_id = _declared_dataset_id(read_dataset_source(source, read_dataset_config), source)
    rest = {key: value for key, value in entry.items() if key not in DATASET_SOURCE_KEYS}
    return {**rest, "id": dataset_id, "source": source}


def _sweep_entries(
    sweep: dict[str, Any], ctx: ConfigContext, read_dataset_config: RawConfigReader
) -> tuple[str, list[dict[str, Any]]]:
    """One `[[dataset_sweeps]]` entry as its label and one `[[datasets]]` entry per value.

    Every value must be one the spec's swept field lists (`SweepValueNotListed` otherwise).
    """
    unknown = sorted(set(sweep) - _DATASET_SWEEP_KEYS)
    if unknown:
        raise ValueError(f"[[dataset_sweeps]] entry has unknown keys: {', '.join(unknown)}.")
    label = sweep.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("[[dataset_sweeps]] entry is missing a non-blank 'label'.")
    spec_text = sweep.get("sweep")
    if not isinstance(spec_text, str) or not spec_text:
        raise ValueError(f"[[dataset_sweeps]] entry '{label}' has no 'sweep' spec path.")
    values = sweep.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError(f"[[dataset_sweeps]] entry '{label}' has no non-empty 'values' list.")
    spec = anchor(spec_text, ctx)
    spec_raw = read_dataset_config(spec)
    entries: list[dict[str, Any]] = []
    for raw_value in values:
        source = SweepMember(spec, sweep_value(raw_value))
        member = sweep_member_raw(spec_raw, source.value)
        entries.append({"id": _declared_dataset_id(member, source), "source": source})
    return label, entries


def _resolve_dataset_entries(
    raw: dict[str, Any], ctx: ConfigContext, read_dataset_config: RawConfigReader
) -> dict[str, list[str]]:
    """Parse `[[datasets]]` and expand `[[dataset_sweeps]]` into them; return each sweep's ids.

    Mutates `raw`: pops `dataset_sweeps` and rewrites `datasets` as entries holding their
    parsed source and their config's id. A malformed `datasets` container is left for
    `CaseConfig`'s own validation to reject; `dataset_sweeps` never reaches it, so a
    malformed one is rejected here.
    """
    datasets = raw.get("datasets", [])
    if isinstance(datasets, list):
        raw["datasets"] = [
            _dataset_entry(entry, ctx, read_dataset_config) if isinstance(entry, dict) else entry
            for entry in datasets
        ]
    sweep_ids: dict[str, list[str]] = {}
    for sweep in _tables(raw.pop("dataset_sweeps", []), "dataset_sweeps"):
        label, entries = _sweep_entries(sweep, ctx, read_dataset_config)
        if label in sweep_ids:
            raise ValueError(f"Duplicate [[dataset_sweeps]] label: '{label}'.")
        raw.setdefault("datasets", []).extend(entries)
        sweep_ids[label] = [entry["id"] for entry in entries]
    return sweep_ids


def _tables(value: object, name: str) -> list[dict[str, Any]]:
    """A popped `[[name]]` array of tables, rejected when it is anything else."""
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"'{name}' must be an array of tables ([[{name}]]), got {value!r}.")
    return value


def _require_assignment_sweep_jobs(sweep: dict[str, Any], dataset_sweep: str) -> list[str]:
    """Extract and validate one [[assignment_sweeps]] entry's 'job' as a list of job ids.

    'job' may be a single string (that one job, broadcast to every dataset in
    the referenced dataset_sweep) or a list of strings (every job crossed with
    every dataset in the referenced dataset_sweep, e.g. testing every POD rank
    against every cg-variant instead of pairing them 1:1 by name).
    """
    job = sweep.get("job")
    jobs = job if isinstance(job, list) else [job] if isinstance(job, str) else None
    if not jobs or any(not isinstance(j, str) or not j.strip() for j in jobs):
        raise ValueError(
            f"[[assignment_sweeps]] entry '{dataset_sweep}' has no non-blank 'job' "
            "(a single job id string, or a non-empty list of job id strings)."
        )
    return jobs


def _expand_assignment_sweeps(raw: dict[str, Any], sweep_ids: Mapping[str, list[str]]) -> None:
    """Expand raw["assignment_sweeps"] into raw["assignments"] entries.

    `sweep_ids` maps each `[[dataset_sweeps]]` label to the ids of its datasets. A malformed
    `assignments` container is left for CaseConfig's own Pydantic validation.
    """
    sweeps = _tables(raw.pop("assignment_sweeps", []), "assignment_sweeps")
    if not sweeps:
        return

    assignments = raw.setdefault("assignments", [])
    for sweep in sweeps:
        dataset_sweep = sweep.get("dataset_sweep")
        if not isinstance(dataset_sweep, str) or not dataset_sweep.strip():
            raise ValueError("[[assignment_sweeps]] entry is missing a non-blank 'dataset_sweep'.")
        job_ids = _require_assignment_sweep_jobs(sweep, dataset_sweep)
        dataset_ids = sweep_ids.get(dataset_sweep)
        if dataset_ids is None:
            raise ValueError(
                f"[[assignment_sweeps]] entry references unknown dataset_sweeps label "
                f"'{dataset_sweep}'."
            )
        assignments.extend(
            {"dataset": dataset_id, "job": job_id}
            for job_id, dataset_id in itertools.product(job_ids, dataset_ids)
        )


class RepeatedSweepPrefixError(ValueError):
    """Two ``[[comparison_sweeps]]`` entries of a case would name their systems alike.

    Attributes:
        case: The case config.
        id_prefix: The repeated prefix.
    """

    def __init__(self, case: Path, id_prefix: str) -> None:
        self.case = case
        self.id_prefix = id_prefix
        super().__init__(
            f"The case '{case}' has several [[comparison_sweeps]] entries with the id_prefix "
            f"'{id_prefix}', which names their systems. Give each its own id_prefix; an entry "
            "that takes it from an rhs_set gets one by writing the set's recipe inline."
        )


def _require_distinct_sweep_prefixes(case: Path, sweeps: Sequence[ComparisonSweepEntry]) -> None:
    """Refuse two sweeps of one prefix before any dataset is generated or model trained.

    Raises:
        RepeatedSweepPrefixError: The first prefix given twice.
    """
    for id_prefix, count in Counter(sweep.id_prefix for sweep in sweeps).items():
        if count > 1:
            raise RepeatedSweepPrefixError(case, id_prefix)


def parse_case_config(
    raw: dict[str, Any],
    ctx: ConfigContext,
    read_config: RawConfigReader = load_raw_toml,
) -> CaseConfig:
    """Expand sets and sweeps, fill dataset ids and validate an already-read case config.

    `read_config` supplies the raw TOML of every set, dataset config and sweep spec the case
    names, so in-memory callers pass a lookup and no file is read.

    Raises:
        RepeatedSweepPrefixError: Two sweeps, written out or from sets, share an ``id_prefix``.
        Every error of `expand_config_sets` and of the case's own validation.
    """
    raw = expand_config_sets(raw, ctx, read_config)
    sweep_ids = _resolve_dataset_entries(raw, ctx, read_config)
    _expand_assignment_sweeps(raw, sweep_ids)
    case = CaseConfig.model_validate(raw, context=ctx.as_pydantic_context())
    _require_distinct_sweep_prefixes(ctx.config_path, case.comparison_sweeps)
    return case


class NoComparisonsError(ValueError):
    """A compare unit that plans no system; the render writes none."""

    def __init__(self) -> None:
        super().__init__(
            "A compare unit must hold at least one [[comparisons]] or [[comparison_sweeps]] entry."
        )


def parse_compare_unit(config: Mapping[str, object], ctx: ConfigContext) -> CaseConfig:
    """Validate the config of a compare unit.

    A report unit holds no system by design (`units.report_unit`), so it has no such check.

    Raises:
        NoComparisonsError: It plans no system.
        Every error of `parse_case_config`.
    """
    unit = parse_case_config(dict(config), ctx)
    if not unit.comparisons and not unit.comparison_sweeps:
        raise NoComparisonsError
    return unit


def load_case_config(path: Path, settings: NeurallsSettings) -> CaseConfig:
    """Read and validate the top-level case TOML with the machine's data roots."""
    return parse_case_config(load_raw_toml(path), ConfigContext.for_file(path, settings))
