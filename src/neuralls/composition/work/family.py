"""The work of a family stage: read the unit, write the family's members under the raw root."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.generation.family_generation import generate_family
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.family import parse_family_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit


def run(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Write every member of the family of the unit at ``unit``; return the written files."""
    context = ConfigContext.for_file(unit, settings)
    return generate_family(parse_family_config(read_unit(unit).config, context))
