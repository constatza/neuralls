"""TOML loading and validation for neuralls-owned config types."""

from __future__ import annotations

import itertools
import tomllib
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from neuralls.platform.config.context import ConfigContext, SymbolicRoots, anchor
from neuralls.platform.config.models.comparison import (
    ComparisonConfig,
    parse_comparison_config,
)
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import (
    DATASET_SOURCE_KEYS,
    DatasetFile,
    DatasetSource,
    SweepMember,
    map_source_file,
    parse_dataset_source,
    source_file,
    sweep_value,
)
from neuralls.platform.config.models.experiments import CaseConfig, SharedTrackingSettings
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.settings import NeurallsSettings, load_case_settings
from neuralls.platform.config.sweep_expansion import sweep_member_raw

TRACKING_CONFIG = PurePosixPath("configs", "tracking.toml")
"""The shared dlkit tracking config, relative to the checkout: every training job reads it."""

_DATASET_SWEEP_KEYS = frozenset({"label", "sweep", "values"})


def load_raw_toml(path: Path) -> dict[str, Any]:
    """Load TOML file as raw dict without validation."""
    with open(path, "rb") as f:
        return tomllib.load(f)


type DatasetConfigReader = Callable[[Path], Mapping[str, Any]]
"""Reads the raw TOML mapping of a dataset config or sweep spec; `load_raw_toml` at the disk edge."""


def read_dataset_source(source: DatasetSource, read: DatasetConfigReader) -> Mapping[str, Any]:
    """The raw dataset config mapping a source names: its file, or the sweep member rendered."""
    match source:
        case DatasetFile(path=path):
            return read(path)
        case SweepMember(sweep=sweep, value=value):
            return sweep_member_raw(read(sweep), value)


def parse_data_config(raw: Mapping[str, Any], ctx: ConfigContext) -> DataConfigFile:
    """Validate an already-read data config with context-aware path expansion."""
    return DataConfigFile.model_validate(raw, context=ctx.as_pydantic_context())


def _read_data_config(
    source: DatasetSource, ctx: ConfigContext, read_config: DatasetConfigReader
) -> DataConfigFile:
    """Read, through ``read_config``, the dataset config ``source`` names and validate it at ``ctx``."""
    return parse_data_config(read_dataset_source(source, read_config), ctx)


def load_data_config(source: DatasetSource, settings: NeurallsSettings) -> DataConfigFile:
    """Read the dataset config a source names and validate it, anchored at the source's file."""
    ctx = ConfigContext.for_file(source_file(source), settings)
    return _read_data_config(source, ctx, load_raw_toml)


def parse_family_config(raw: Mapping[str, object], ctx: ConfigContext) -> FamilyConfigFile:
    """Validate an already-read family config with context-aware path expansion."""
    return FamilyConfigFile.model_validate(dict(raw), context=ctx.as_pydantic_context())


def _read_family_config(ctx: ConfigContext, read_config: DatasetConfigReader) -> FamilyConfigFile:
    """Read, through ``read_config``, the family config at ``ctx.config_path`` and validate it."""
    return parse_family_config(read_config(ctx.config_path), ctx)


def load_family_config(path: Path, settings: NeurallsSettings) -> FamilyConfigFile:
    """Read a family config TOML and validate it, expanding its output directory."""
    return _read_family_config(ConfigContext.for_file(path, settings), load_raw_toml)


def load_comparison_config(path: Path, settings: NeurallsSettings) -> ComparisonConfig:
    """Load and validate a comparison TOML using context-aware path expansion."""
    raw = load_raw_toml(path)
    ctx = ConfigContext.for_file(path, settings)
    return parse_comparison_config(raw, context=ctx)


def _declared_dataset_id(dataset_raw: Mapping[str, Any], source: DatasetSource) -> str:
    """The `id` a dataset config declares: the id of its `[[datasets]]` entry."""
    dataset_id = dataset_raw.get("id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError(f"The dataset config of {source} declares no 'id'.")
    return dataset_id


def _dataset_entry(
    entry: dict[str, Any], ctx: ConfigContext, read_dataset_config: DatasetConfigReader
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
    sweep: dict[str, Any], ctx: ConfigContext, read_dataset_config: DatasetConfigReader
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
    raw: dict[str, Any], ctx: ConfigContext, read_dataset_config: DatasetConfigReader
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


def parse_case_config(
    raw: dict[str, Any],
    ctx: ConfigContext,
    read_dataset_config: DatasetConfigReader = load_raw_toml,
) -> CaseConfig:
    """Expand sweeps, fill dataset ids and validate an already-read case config.

    `read_dataset_config` supplies the raw TOML of every dataset config and sweep spec a
    `[[datasets]]` or `[[dataset_sweeps]]` entry names, so in-memory callers pass a lookup
    and no file is read. Mutates `raw`.
    """
    sweep_ids = _resolve_dataset_entries(raw, ctx, read_dataset_config)
    _expand_assignment_sweeps(raw, sweep_ids)
    return CaseConfig.model_validate(raw, context=ctx.as_pydantic_context())


def _read_case_config(ctx: ConfigContext, read_config: DatasetConfigReader) -> CaseConfig:
    """Read and validate the case TOML at ``ctx.config_path``: the disk edge of `parse_case_config`.

    Reads, through ``read_config``, the case TOML and every dataset config and sweep spec it
    names, and no other file.
    """
    return parse_case_config(dict(read_config(ctx.config_path)), ctx, read_config)


def load_case_config(path: Path, settings: NeurallsSettings) -> CaseConfig:
    """Read and validate the top-level case TOML with the machine's data roots."""
    return _read_case_config(ConfigContext.for_file(path, settings), load_raw_toml)


class ConfigOutsideRepositoryError(ValueError):
    """A symbolic load would read a config outside the repository.

    Configs are read from the checkout, which every machine shares: a config under a data
    root, the home directory or a machine's own directory differs per machine, and in a
    symbolic load a data root and the home are sentinels no file exists under.

    Attributes:
        path: The config's absolute path.
        repo_root: The repository it lies outside of.
    """

    def __init__(self, path: Path, repo_root: Path) -> None:
        self.path = path
        self.repo_root = repo_root
        super().__init__(
            f"The config '{path}' is outside the repository '{repo_root}'; a symbolic load "
            "reads only the case, dataset, sweep and family configs of the checkout."
        )


def _read_repository_config(path: Path, roots: SymbolicRoots) -> Mapping[str, Any]:
    """`load_raw_toml` for a symbolic load: a config outside the repository is rejected unread.

    Raises:
        ConfigOutsideRepositoryError: ``path`` is not inside ``roots.repo_root`` (lexically).
    """
    if not path.is_relative_to(roots.repo_root):
        raise ConfigOutsideRepositoryError(path, roots.repo_root)
    return load_raw_toml(path)


def load_symbolic_case_config(path: Path, roots: SymbolicRoots) -> CaseConfig:
    """Read and validate the top-level case TOML with sentinel roots (`SymbolicRoots`).

    Every machine loads the same config: no profile, environment variable, env file or data
    file is read, and every config read (the case and each dataset config and sweep spec it
    names) lies inside ``roots.repo_root``.

    Raises:
        ConfigOutsideRepositoryError: The case (once resolved), a dataset config or a sweep
            spec is outside the repository.
    """
    return _read_case_config(
        ConfigContext.symbolic(path, roots), partial(_read_repository_config, roots=roots)
    )


def load_symbolic_data_config(source: DatasetSource, roots: SymbolicRoots) -> DataConfigFile:
    """Read and validate the dataset config ``source`` names with sentinel roots.

    The symbolic form of `load_data_config`: a sweep member is rendered in memory, and the
    dataset config or sweep spec read (once resolved) must lie inside ``roots.repo_root``.

    Raises:
        ConfigOutsideRepositoryError: The dataset config or sweep spec is outside the
            repository.
    """
    resolved = map_source_file(source, Path.resolve)
    return _read_data_config(
        resolved,
        ConfigContext.symbolic(source_file(resolved), roots),
        partial(_read_repository_config, roots=roots),
    )


def load_symbolic_family_config(path: Path, roots: SymbolicRoots) -> FamilyConfigFile:
    """Read and validate a family config with sentinel roots; the symbolic `load_family_config`.

    Raises:
        ConfigOutsideRepositoryError: The family config (once resolved) is outside the
            repository.
    """
    return _read_family_config(
        ConfigContext.symbolic(path, roots), partial(_read_repository_config, roots=roots)
    )


def load_case(path: Path, env_file: Path | None = None) -> tuple[CaseConfig, NeurallsSettings]:
    """Load one case config together with its resolved runtime settings."""
    settings = load_case_settings(env_file)
    return load_case_config(path, settings), settings


def load_tracking_config(path: Path) -> SharedTrackingSettings | None:
    """Load the shared dlkit tracking config's [tracking] section.

    Args:
        path: The checkout's `TRACKING_CONFIG`.

    Returns:
        Validated ``SharedTrackingSettings`` when the file exists and has a [tracking] section,
        ``None`` if the file is missing or has no [tracking] section.
    """
    if not path.exists():
        return None
    raw = load_raw_toml(path)
    section = raw.get("tracking")
    if not section:
        return None
    return SharedTrackingSettings.model_validate(section)
