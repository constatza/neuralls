"""Data-config driven helpers for collection and generation scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger
from pydantic import ValidationError

from neuralls.composition.generation.dataset_builder import is_dataset_reusable
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.processing import process_config
from neuralls.composition.generation.split_pinning import pin_split, plan_split
from neuralls.composition.identity.generation import generation_identity
from neuralls.domain.generation.sample_ids import _is_glob_expression
from neuralls.platform.config.loaders import load_data_config
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import DatasetSource
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.base import load_matrix
from neuralls.platform.storage.dataset_readers import load_matrix_sample_index


def _pin_split(dataset_dir: Path, config: DataConfigFile) -> None:
    """Pin the split `config` yields for the dataset's matrix bindings."""
    split = plan_split(load_matrix_sample_index(dataset_dir), config.split)
    pin_split(dataset_dir, split, config.split, FS_SPLIT_STORE)


def process_data_from_config(
    source: DatasetSource,
    settings: NeurallsSettings,
    *,
    force: bool = False,
) -> Path:
    """Unified entry point for data collection and generation.

    This function handles both data collection (from existing RHS archives)
    and synthetic data generation through the same unified pipeline.

    Args:
        source: Where the dataset configuration is read from.
        settings: Resolved runtime settings.
        force: Regenerate even if a matching dataset already exists.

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

    # Identity is derived from config + raw source bytes, before any source is
    # loaded, so a reusable dataset never pays for loading the matrix.
    identity = generation_identity(config)
    dataset_dir = (config.output.data_dir or settings.processed_dir) / config.id
    if not force and is_dataset_reusable(dataset_dir, identity):
        logger.info(f"Dataset already exists at '{dataset_dir}'; skipping regeneration.")
        _pin_split(dataset_dir, config)
        return dataset_dir

    # Glob paths fan out to multiple matrix files; GlobMatrixStream handles loading.
    # Eager single-file load is only needed for the provide_rhs=True edge case.
    matrix: np.ndarray | None = (
        None if _is_glob_expression(matrix_path) else load_matrix(Path(matrix_path))
    )
    try:
        written_dir = process_config(
            config,
            matrix,
            force=force,
            identity=identity,
            matrix_format=config.output.matrix_format,
            sparsity_pattern=config.output.sparsity_pattern,
            matrix_replication=config.output.matrix_replication,
        )
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    _pin_split(written_dir, config)
    return written_dir
