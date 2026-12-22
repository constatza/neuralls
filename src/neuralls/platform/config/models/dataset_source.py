"""Where a dataset config is read from: its own TOML file, or one member of a sweep spec.

A case names a dataset either by its config file (``path = "..."``) or by a ``*.sweep.toml``
spec and the swept value (``sweep = "...", value = N``). Both forms are written the same way
wherever a source is persisted, through ``parse_dataset_source`` and ``dataset_source_to_toml``.

A source's identity (its ``canonical`` form, so the digest of any config holding it) is the
content of the dataset config it names: the file's, or the rendered member's. A member's
identity therefore changes only when its own rendered config changes, never when its spec
lists another value.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator, PlainSerializer, ValidationInfo

from neuralls.platform.config.context import ConfigContext, anchor
from neuralls.platform.config.sweep_expansion import SweepValue, sweep_member_raw
from neuralls.shared.digest import Digest, Json, canonical, toml_data_digest, toml_digest

PATH_KEY = "path"
SWEEP_KEY = "sweep"
VALUE_KEY = "value"
DATASET_SOURCE_KEYS = frozenset({PATH_KEY, SWEEP_KEY, VALUE_KEY})
"""The TOML keys a dataset source is written with."""


@dataclass(frozen=True, slots=True)
class DatasetFile:
    """A dataset config read from its own TOML file."""

    path: Path


@dataclass(frozen=True, slots=True)
class SweepMember:
    """One member of a ``*.sweep.toml`` spec: the spec with its swept field set to ``value``."""

    sweep: Path
    value: SweepValue


type DatasetSource = DatasetFile | SweepMember


class DatasetSourceErrorReason(StrEnum):
    """Why a TOML mapping names no valid dataset source."""

    PATH_AND_SWEEP = "path_and_sweep"
    NO_SOURCE = "no_source"
    INCOMPLETE_SWEEP = "incomplete_sweep"
    BAD_VALUE = "bad_value"
    UNKNOWN_KEY = "unknown_key"
    RELATIVE_PATH = "relative_path"


class DatasetSourceError(ValueError):
    """A TOML mapping names neither, both, or a malformed dataset source."""

    def __init__(self, reason: DatasetSourceErrorReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def source_file(source: DatasetSource) -> Path:
    """The TOML file a source reads: the dataset config, or the sweep spec."""
    match source:
        case DatasetFile(path=path):
            return path
        case SweepMember(sweep=sweep):
            return sweep


def map_source_file(source: DatasetSource, move: Callable[[Path], Path]) -> DatasetSource:
    """The same source read from ``move(source_file(source))`` instead."""
    match source:
        case DatasetFile(path=path):
            return DatasetFile(move(path))
        case SweepMember(sweep=sweep, value=value):
            return SweepMember(move(sweep), value)


def sweep_value(value: object) -> SweepValue:
    """Narrow a TOML value to a sweep value; a bool, table or list is rejected."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise DatasetSourceError(
            DatasetSourceErrorReason.BAD_VALUE,
            f"A sweep value must be an integer, float or string, got {value!r}.",
        )
    return value


def _source_path(value: object, key: str, ctx: ConfigContext | None) -> Path:
    """Anchor one path key at ``ctx``; without a context the path must already be absolute."""
    if not isinstance(value, str | Path):
        raise DatasetSourceError(
            DatasetSourceErrorReason.BAD_VALUE, f"Dataset '{key}' must be a path, got {value!r}."
        )
    if ctx is not None:
        return anchor(str(value), ctx)
    path = Path(value)
    if not path.is_absolute():
        raise DatasetSourceError(
            DatasetSourceErrorReason.RELATIVE_PATH,
            f"Dataset '{key}' {value!r} is relative and no config file anchors it.",
        )
    return path


def parse_dataset_source(raw: Mapping[str, object], ctx: ConfigContext | None) -> DatasetSource:
    """Read ``{path = ...}`` or ``{sweep = ..., value = ...}``.

    Args:
        raw: The mapping holding only the source keys.
        ctx: Context anchoring a relative path at its config file; without one (a persisted
            source) every path must be absolute.

    Raises:
        DatasetSourceError: The mapping holds another key, names both forms, neither, half a
            sweep, a bad value, or a relative path without a context.
    """
    unknown = sorted(str(key) for key in raw if key not in DATASET_SOURCE_KEYS)
    if unknown:
        raise DatasetSourceError(
            DatasetSourceErrorReason.UNKNOWN_KEY,
            f"A dataset source holds only 'path', or 'sweep' and 'value'; got {unknown}.",
        )
    has_path, has_sweep, has_value = (key in raw for key in (PATH_KEY, SWEEP_KEY, VALUE_KEY))
    if has_path and (has_sweep or has_value):
        raise DatasetSourceError(
            DatasetSourceErrorReason.PATH_AND_SWEEP,
            "A dataset is named by 'path' or by 'sweep' and 'value', never both.",
        )
    if has_path:
        return DatasetFile(_source_path(raw[PATH_KEY], PATH_KEY, ctx))
    if has_sweep and has_value:
        return SweepMember(
            _source_path(raw[SWEEP_KEY], SWEEP_KEY, ctx), sweep_value(raw[VALUE_KEY])
        )
    if has_sweep or has_value:
        raise DatasetSourceError(
            DatasetSourceErrorReason.INCOMPLETE_SWEEP,
            "A sweep member needs both 'sweep' (the *.sweep.toml spec) and 'value'.",
        )
    raise DatasetSourceError(
        DatasetSourceErrorReason.NO_SOURCE,
        "A dataset needs 'path' or 'sweep' and 'value'.",
    )


def dataset_source_to_toml(
    source: DatasetSource, path_text: Callable[[Path], str] = str
) -> dict[str, str | int | float]:
    """Write a source back in the TOML form ``parse_dataset_source`` reads.

    ``path_text`` writes the source's file path; a stage unit passes one that names the
    path by its root placeholder or relative to the unit (`unit_writer.UnitLocation`).
    """
    match source:
        case DatasetFile(path=path):
            return {PATH_KEY: path_text(path)}
        case SweepMember(sweep=sweep, value=value):
            return {SWEEP_KEY: path_text(sweep), VALUE_KEY: value}


def sweep_member_digest(spec: Mapping[str, Any], value: SweepValue, sweep: Path) -> Digest:
    """The content digest of the member at ``value`` of the spec read from ``sweep``.

    The member is digested as if it were a file beside the spec, so it equals the digest of
    the same config written out as its own file, and no other listed value enters it.
    """
    return toml_data_digest(sweep_member_raw(spec, value), sweep)


def dataset_source_digest(source: DatasetSource) -> Digest:
    """The content digest of the dataset config a source names: its file, or its member."""
    match source:
        case DatasetFile(path=path):
            return toml_digest(path)
        case SweepMember(sweep=sweep, value=value):
            with sweep.open("rb") as handle:
                return sweep_member_digest(tomllib.load(handle), value, sweep)


@canonical.register(DatasetFile)
@canonical.register(SweepMember)
def _canonical_source(source: DatasetFile | SweepMember) -> Json:
    """A source's identity is its dataset config's content, never its location."""
    return dataset_source_digest(source)


def _validate_source_field(value: object, info: ValidationInfo) -> object:
    """Parse a TOML mapping into a source, anchored at the validation context when given."""
    if not isinstance(value, Mapping):
        return value
    ctx = None if info.context is None else ConfigContext.from_pydantic_context(info.context)
    return parse_dataset_source(value, ctx)


DatasetSourceField = Annotated[
    DatasetSource,
    BeforeValidator(_validate_source_field),
    PlainSerializer(dataset_source_to_toml),
]
"""A pydantic field holding a dataset source in its one TOML form."""
