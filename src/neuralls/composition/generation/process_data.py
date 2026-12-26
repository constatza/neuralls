"""Data-config driven helpers for collection and generation scripts."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from neuralls.composition.generation.dataset_builder import build_dataset, start_build
from neuralls.composition.generation.dataset_plan import plan_dataset
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.platform.config.loaders.dataset import load_data_config
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import DatasetSource
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.types import DatasetId


def process_data_from_config(
    source: DatasetSource,
    settings: NeurallsSettings,
    timings: GenerationTimingStore,
) -> Path:
    """Read the dataset config ``source`` names and generate its dataset (`generate_dataset`)."""
    return generate_dataset(load_data_config(source, settings), settings, timings)


def generate_dataset(
    config: DataConfigFile,
    settings: NeurallsSettings,
    timings: GenerationTimingStore,
) -> Path:
    """Unified entry point for data collection and generation.

    This function handles both data collection (from existing RHS archives)
    and synthetic data generation through the same unified pipeline. It always
    writes the dataset its config names, replacing one already there: deciding
    whether an existing dataset is current is DVC's job, not this function's.
    The dataset's earlier timing is discarded once the build has started and the new one kept
    in ``timings``, outside the dataset directory, only once the dataset and its split are
    written: a generation that fails part-way leaves no timing, never the previous
    generation's. A generation that is refused, for its config or because the dataset is in use,
    leaves the dataset and its timing as they are.

    Args:
        config: The dataset config.
        settings: Resolved runtime settings.
        timings: Where the generation's wall time and peak memory are kept.

    Returns:
        Path to output dataset directory.

    Raises:
        ValueError: The config cannot be generated; nothing changed if the config alone
            shows it (`plan_dataset`).
        DatasetInUseError: Another run reads or generates the dataset; nothing changed.
    """
    data_dir = config.output.data_dir or settings.processed_dir
    config = config.model_copy(update={"output": config.output.with_data_dir(data_dir)})

    dataset = DatasetId(config.id)
    try:
        planned = plan_dataset(config)
        with start_build(data_dir / config.id, config.output.dataset_format) as build:
            timings.discard(dataset)
            generated = build_dataset(
                planned.source,
                planned.spec,
                build,
                source_provenance=planned.source_provenance,
                split=planned.split,
                matrix_format=config.output.matrix_format,
                sparsity_pattern=config.output.sparsity_pattern,
                matrix_replication=config.output.matrix_replication,
            )
            timings.write(dataset, generated.timing)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    return generated.directory
