"""Validate a matrix family config."""

from __future__ import annotations

from collections.abc import Mapping

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.models.family import FamilyConfigFile


def parse_family_config(raw: Mapping[str, object], ctx: ConfigContext) -> FamilyConfigFile:
    """Validate an already-read family config with context-aware path expansion."""
    return FamilyConfigFile.model_validate(dict(raw), context=ctx.as_pydantic_context())
