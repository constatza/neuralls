"""A job config with the dlkit profiles it names merged in: the job a stage loads.

A dlkit job names profile files under ``[run]``, each the base of one top-level section.
``load_job`` merges them when it loads the job, so a stage reading the raw job would depend on
every profile file and rerun for a comment in any of them. The render merges them once, as
``load_job`` does, and writes the result as the job's unit, which ``load_job`` loads to the same
validated job. dlkit has no public call that returns the merged mapping, and a dump of the
validated job does not load back, so the merge is done here on the raw mappings.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Final
from urllib.parse import urlsplit

from dlkit.infrastructure.config.core.sources import DLKitTomlSource
from dlkit.infrastructure.config.factories import deep_merge
from dlkit.infrastructure.config.job_config import JobConfig
from dlkit.infrastructure.config.run_settings import RunSettings

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders.symbolic import read_repository_config
from neuralls.platform.config.models.pod_job import POD_RUN_TYPE

_RUN: Final = "run"
_PROFILED_SECTIONS: Final = tuple(
    name for name in JobConfig.model_fields if name in RunSettings.model_fields
)
"""The job sections a ``[run]`` key of the same name may give a profile file for."""
_FILE_FIELDS: Final = (
    "data.root",
    "data.root_dir",
    "model.checkpoint",
    "search.storage",
    "training.resume_from_checkpoint",
)
"""Fields that name a file or directory whatever their value. dlkit opens a relative
``resume_from_checkpoint`` and an SQLite ``storage`` URL as they are, without resolving them, so
their values do not show it. It reads ``data.root`` under both names."""
_FILE_URL_SCHEME: Final = "file"


class JobNamesFileError(ValueError):
    """A dlkit job or profile naming a file: a checkpoint, a dataset, a split, a directory.

    Training gives the job its dataset, split and directories, and no stage depends on a file
    a job names, so a change to it would go unseen.

    Attributes:
        path: The job or profile config.
        fields: The dotted TOML locations of the values.
    """

    def __init__(self, path: Path, fields: tuple[str, ...]) -> None:
        super().__init__(
            f"'{path}' names files in {', '.join(fields)}, which no stage would depend on; "
            "remove them."
        )
        self.path = path
        self.fields = fields


class MissingProfileSectionError(ValueError):
    """A profile file without the section it is named for.

    Attributes:
        path: The profile file.
        section: The section.
    """

    def __init__(self, path: Path, section: str) -> None:
        super().__init__(f"The profile '{path}' has no [{section}] section.")
        self.path = path
        self.section = section


@dataclass(frozen=True, slots=True)
class MergedJob:
    """A job config that names no other file.

    Attributes:
        document: Its TOML mapping, every profile merged in.
        files: The config files it was read from: the job, then its profiles.
    """

    document: Mapping[str, Any]
    files: tuple[Path, ...]


def read_merged_job(path: Path, roots: SymbolicRoots) -> MergedJob:
    """Read the job at ``path`` and merge the profiles it names, as dlkit's ``load_job`` does.

    The job's own values win over a profile's. A POD recipe names no profile and is returned
    as it is.

    Raises:
        ConfigOutsideRepositoryError: The job or a profile lies outside the repository.
        JobNamesFileError: The job or a profile names a file besides its profiles.
        MissingProfileSectionError: A profile lacks its section.
    """
    job = read_repository_config(path, roots)
    run = job.get(_RUN)
    if not isinstance(run, Mapping) or run.get("type") == POD_RUN_TYPE:
        return MergedJob(job, (path,))
    named = {
        section: (path.parent / run[section]).resolve()
        for section in _PROFILED_SECTIONS
        if isinstance(run.get(section), str)
    }
    own = {**job, _RUN: {key: value for key, value in run.items() if key not in named}}
    _require_no_file(path, own)
    base: dict[str, Any] = {}
    for section, file in named.items():
        profile = read_repository_config(file, roots)
        if section not in profile:
            raise MissingProfileSectionError(file, section)
        _require_no_file(file, {section: profile[section]})
        base[section] = profile[section]
    return MergedJob(deep_merge(base, own), (path, *named.values()))


def _require_no_file(path: Path, document: Mapping[str, Any]) -> None:
    """Refuse a value of ``document`` in a field that names a file, or that names one itself.

    A value names a file when dlkit resolves it as a path, or it is an absolute path or a
    ``file:`` URL.

    Raises:
        JobNamesFileError: Naming every such value.
    """
    resolved = dict(_leaves(DLKitTomlSource(path)()))
    fields = tuple(
        field
        for field, value in _leaves(document)
        if _is_file_field(field)
        or (
            isinstance(value, str) and (_names_a_file(value) or resolved.get(field, value) != value)
        )
    )
    if fields:
        raise JobNamesFileError(path, fields)


def _is_file_field(field: str) -> bool:
    """Whether ``field`` is one of `_FILE_FIELDS`, or lies inside one given as a table."""
    return any(field == name or field.startswith(f"{name}.") for name in _FILE_FIELDS)


def _names_a_file(text: str) -> bool:
    return (
        PurePosixPath(text).is_absolute()
        or PureWindowsPath(text).is_absolute()
        or urlsplit(text).scheme == _FILE_URL_SCHEME
    )


def _leaves(value: object, field: str = "") -> Iterator[tuple[str, object]]:
    """Every scalar inside ``value`` with its dotted location."""
    match value:
        case Mapping():
            for key, item in value.items():
                yield from _leaves(item, f"{field}.{key}" if field else str(key))
        case list() | tuple():
            for index, item in enumerate(value):
                yield from _leaves(item, f"{field}[{index}]")
        case _:
            yield field, value
