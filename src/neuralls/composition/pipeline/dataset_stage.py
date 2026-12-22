"""Run one dataset unit: the ``dataset-*`` stage's work, with the machine's data roots."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.generation.default_services import generation_timings_for
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings


def run_dataset_unit(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Build the dataset the config at ``unit`` names; return its directory.

    Its timing goes to ``timings/datasets/<id>.toml`` of the checkout holding ``unit``.
    """
    return (process_data_from_config(DatasetFile(unit), settings, generation_timings_for(unit)),)
