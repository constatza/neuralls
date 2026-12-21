"""Where a dataset config is read from: its own TOML file, or one member of a sweep spec.

A case names a dataset either by its config file (``path = "..."``) or by a ``*.sweep.toml``
spec and the swept value (``sweep = "...", value = N``). Both forms are written the same way
wherever a source is persisted, through ``parse_dataset_source`` and ``dataset_source_to_toml``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator, PlainSerializer, ValidationInfo

from neuralls.platform.config.context import ConfigContext, anchor
from neuralls.shared.digest import InputConfig

type SweepValue = int | float | str
"""One value of a sweep spec's swept field, as TOML writes it."""

PATH_KEY = "path"
SWEEP_KEY = "sweep"
VALUE_KEY = "value"
DATASET_SOURCE_KEYS = frozenset({PATH_KEY, SWEEP_KEY, VALUE_KEY})
"""The TOML keys a dataset source is written with."""


@dataclass(frozen=True, slots=True)
class DatasetFile:
    """A dataset config read from its own TOML file."""

    path: Annotated[Path, InputConfig()]


@dataclass(frozen=True, slots=True)
class SweepMember:
    """One member of a ``*.sweep.toml`` spec: the spec with its swept field set to ``value``."""

    spec: Annotated[Path, InputConfig()]
    value: SweepValue


type DatasetSource = DatasetFile | SweepMember


class DatasetSourceErrorReason(StrEnum):
    """Why a TOML mapping names no valid dataset source."""

    PATH_AND_SWEEP = "path_and_sweep"
    NO_SOURCE = "no_source"
    INCOMPLETE_SWEEP = "incomplete_sweep"
    BAD_VALUE = "bad_value"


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
        case SweepMember(spec=spec):
            return spec


def map_source_file(source: DatasetSource, move: Callable[[Path], Path]) -> DatasetSource:
    """The same source read from ``move(source_file(source))`` instead."""
    match source:
        case DatasetFile(path=path):
            return DatasetFile(move(path))
        case SweepMember(spec=spec, value=value):
            return SweepMember(move(spec), value)


def sweep_value(value: object) -> SweepValue:
    """Narrow a TOML value to a sweep value; a bool, table or list is rejected."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise DatasetSourceError(
            DatasetSourceErrorReason.BAD_VALUE,
            f"A sweep value must be an integer, float or string, got {value!r}.",
        )
    return value


def _source_path(value: object, key: str, ctx: ConfigContext | None) -> Path:
    """Anchor one path key at ``ctx``; without a context the path is taken as anchored."""
    if isinstance(value, Path) and ctx is None:
        return value
    if not isinstance(value, str | Path):
        raise DatasetSourceError(
            DatasetSourceErrorReason.BAD_VALUE, f"Dataset '{key}' must be a path, got {value!r}."
        )
    return Path(value) if ctx is None else anchor(str(value), ctx)


def parse_dataset_source(raw: Mapping[str, object], ctx: ConfigContext | None) -> DatasetSource:
    """Read ``{path = ...}`` or ``{sweep = ..., value = ...}``; other keys are ignored.

    Args:
        raw: The mapping holding the source keys.
        ctx: Context anchoring a relative path at its config file; ``None`` keeps paths as given.

    Raises:
        DatasetSourceError: The mapping names both forms, neither, half a sweep, or a bad value.
    """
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


def dataset_source_to_toml(source: DatasetSource) -> dict[str, str | int | float]:
    """Write a source back in the TOML form ``parse_dataset_source`` reads."""
    match source:
        case DatasetFile(path=path):
            return {PATH_KEY: str(path)}
        case SweepMember(spec=spec, value=value):
            return {SWEEP_KEY: str(spec), VALUE_KEY: value}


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
