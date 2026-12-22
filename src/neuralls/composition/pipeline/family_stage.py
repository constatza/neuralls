"""Run one family unit: the ``family-*`` stage's work, with the machine's data roots."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.generation.family_generation import generate_family
from neuralls.platform.config.loaders import load_family_config
from neuralls.platform.config.settings import NeurallsSettings


def run_family_unit(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Write every member of the family config at ``unit``; return the written files."""
    return generate_family(load_family_config(unit, settings))
