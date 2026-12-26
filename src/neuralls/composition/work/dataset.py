"""The work of a dataset stage: read the unit, build its dataset and record its timing."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.generation.default_services import generation_timings_for
from neuralls.composition.generation.process_data import generate_dataset
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.dataset import parse_data_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit


def run(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Build the dataset of the unit at ``unit``; return its directory.

    Its timing goes to ``timings/datasets/<id>.toml`` of the checkout holding ``unit``.

    Raises:
        Every error of `generate_dataset`.
    """
    context = ConfigContext.for_file(unit, settings)
    config = parse_data_config(read_unit(unit).config, context)
    return (generate_dataset(config, settings, generation_timings_for(unit)),)
