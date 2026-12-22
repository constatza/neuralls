"""Data-config driven helpers for collection and generation scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import ValidationError

from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.generation.processing import process_config
from neuralls.composition.generation.split_pinning import pin_split, plan_split
from neuralls.domain.generation.sample_ids import _is_glob_expression
from neuralls.platform.config.loaders import load_data_config
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import DatasetSource
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.base import load_matrix
from neuralls.platform.storage.dataset_readers import load_matrix_sample_index
from neuralls.shared.types import DatasetId


def _pin_split(dataset_dir: Path, config: DataConfigFile) -> None:
    """Pin the split `config` yields for the dataset's matrix bindings."""
    split = plan_split(load_matrix_sample_index(dataset_dir), config.split)
    pin_split(dataset_dir, split, config.split, FS_SPLIT_STORE)


def process_data_from_config(
    source: DatasetSource,
    settings: NeurallsSettings,
    timings: GenerationTimingStore,
) -> Path:
    """Unified entry point for data collection and generation.

    This function handles both data collection (from existing RHS archives)
    and synthetic data generation through the same unified pipeline. It always
    writes the dataset its config names, replacing one already there: deciding
    whether an existing dataset is current is DVC's job, not this function's.
    The dataset's earlier timing is discarded before the build and the new one kept in
    ``timings``, outside the dataset directory, only once the dataset and its split are
    written: a generation that fails part-way leaves no timing, never the previous
    generation's.

    Args:
        source: Where the dataset configuration is read from.
        settings: Resolved runtime settings.
        timings: Where the generation's wall time and peak memory are kept.

    Returns:
        Path to output dataset directory.
    """
    config = load_data_config(source, settings)
    if config.source.matrix_path is None:
        raise ValueError("Missing 'source.matrix_path' in config")

    if config.output.data_dir is None:
        config = config.model_copy(
            update={"output": config.output.with_data_dir(settings.processed_dir)}
        )

    matrix_path = config.source.matrix_path
    if matrix_path is None:
        raise ValueError("Missing 'source.matrix_path' in config")

    # Glob paths fan out to multiple matrix files; GlobMatrixStream handles loading.
    # Eager single-file load is only needed for the provide_rhs=True edge case.
    matrix: np.ndarray | None = (
        None if _is_glob_expression(matrix_path) else load_matrix(Path(matrix_path))
    )
    dataset = DatasetId(config.id)
    timings.discard(dataset)
    try:
        generated = process_config(
            config,
            matrix,
            matrix_format=config.output.matrix_format,
            sparsity_pattern=config.output.sparsity_pattern,
            matrix_replication=config.output.matrix_replication,
        )
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    _pin_split(generated.directory, config)
    timings.write(dataset, generated.timing)
    return generated.directory
