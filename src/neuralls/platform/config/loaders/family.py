"""Read and validate a matrix family config."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.toml_file import load_raw_toml
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.settings import NeurallsSettings


def parse_family_config(raw: Mapping[str, object], ctx: ConfigContext) -> FamilyConfigFile:
    """Validate an already-read family config with context-aware path expansion."""
    return FamilyConfigFile.model_validate(dict(raw), context=ctx.as_pydantic_context())


def load_family_config(path: Path, settings: NeurallsSettings) -> FamilyConfigFile:
    """Read a family config TOML and validate it, expanding its output directory."""
    return parse_family_config(load_raw_toml(path), ConfigContext.for_file(path, settings))
