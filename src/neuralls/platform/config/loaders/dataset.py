"""Read and validate a dataset config: a file or a sweep member."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.toml_file import RawConfigReader, load_raw_toml
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import (
    DatasetFile,
    DatasetSource,
    DatasetUnit,
    SweepMember,
    source_file,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.sweep_expansion import sweep_member_raw
from neuralls.platform.config.unit_file import parse_unit


def read_dataset_source(source: DatasetSource, read: RawConfigReader) -> Mapping[str, Any]:
    """The raw dataset config mapping a source names.

    A file's own mapping, a sweep member rendered from its spec, or a unit without its header.
    """
    match source:
        case DatasetFile(path=path):
            return read(path)
        case SweepMember(sweep=sweep, value=value):
            return sweep_member_raw(read(sweep), value)
        case DatasetUnit(path=path):
            return parse_unit(path, read(path)).config


def parse_data_config(raw: Mapping[str, Any], ctx: ConfigContext) -> DataConfigFile:
    """Validate an already-read data config with context-aware path expansion."""
    return DataConfigFile.model_validate(raw, context=ctx.as_pydantic_context())


def load_data_config(source: DatasetSource, settings: NeurallsSettings) -> DataConfigFile:
    """Read the dataset config a source names and validate it, anchored at the source's file."""
    ctx = ConfigContext.for_file(source_file(source), settings)
    return parse_data_config(read_dataset_source(source, load_raw_toml), ctx)
