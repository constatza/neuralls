"""Batch dataset generation workflow: generate all datasets from a case config.

Key Functions:
    - ``generate_batch()``: Iterates ``[[datasets]]`` in the case config and
      calls ``process_data_from_config()`` for each entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from neuralls.composition.assignments.assignment_subjects import case_notation
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.platform.config.models.dataset_source import DatasetSource, map_source_file
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.resolution import resolve_registry_path
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.tracking.run_names import render_dataset_label
from neuralls.shared.scientific_description.policy import NotationPolicy


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Immutable result for a single generated dataset.

    Attributes:
        dataset_id: Dataset registry id (from ``[[datasets]]``).
        data_source: The dataset config source, its file anchored at the case directory.
        output_dir: Directory written by ``process_data_from_config``.
        dataset: What the written dataset is, from the provenance stamped on it.
        notation: The case's symbol policy, which renders ``dataset``.
    """

    dataset_id: str
    data_source: DatasetSource
    output_dir: Path
    dataset: DatasetPresentation
    notation: NotationPolicy


def generate_batch(
    cfg: CaseConfig,
    configs_dir: Path,
    settings: NeurallsSettings,
    timings: GenerationTimingStore,
) -> list[GenerationResult]:
    """Generate all datasets listed in the case config.

    Iterates ``cfg.datasets``, anchors each entry's source file at ``configs_dir``, and
    calls ``process_data_from_config()`` for each one, the function ``generate-single``
    calls, so every dataset is written whether or not one already exists.

    Args:
        cfg: Validated case configuration.
        configs_dir: Parent directory of the case TOML (for anchoring relative
            dataset config and sweep spec paths).
        settings: Resolved runtime settings.
        timings: Where each generation's wall time and peak memory are kept.

    Returns:
        List of ``GenerationResult`` in the same order as ``cfg.datasets``.
    """
    notation = case_notation(cfg)
    results: list[GenerationResult] = []
    for entry in cfg.datasets:
        source = map_source_file(
            entry.source, lambda path: resolve_registry_path(configs_dir, path)
        )
        output_dir = process_data_from_config(source, settings, timings)
        result = GenerationResult(
            dataset_id=entry.id,
            data_source=source,
            output_dir=output_dir,
            dataset=load_dataset_presentation(output_dir),
            notation=notation,
        )
        results.append(result)
        logger.info("{} ready: {}", render_dataset_label(result.dataset, notation), output_dir)
    return results
