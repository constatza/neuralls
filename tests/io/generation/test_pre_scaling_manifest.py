"""Manifests written before system scaling: rejected on read, rewritten by generation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from tests.dataset_support import generate_config

from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.storage.manifest_io import read_dataset_manifest


def _generate(config: DataConfigFile) -> Path:
    assert config.output.data_dir is not None
    return generate_config(config, config.output.data_dir)


def test_generation_rewrites_a_pre_scaling_dataset(
    data_config: DataConfigFile, rewrite_as_pre_scaling_manifest: Callable[[Path], None]
) -> None:
    dataset_dir = _generate(data_config)
    rewrite_as_pre_scaling_manifest(dataset_dir)

    _generate(data_config)

    assert read_dataset_manifest(dataset_dir).scaling.scaling == data_config.generation.scaling
