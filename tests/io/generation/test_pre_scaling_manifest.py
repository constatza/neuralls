"""Manifests written before system scaling: rejected on read, rewritten by generation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.composition.generation.processing import process_config
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.storage.manifest import InvalidDatasetManifestError
from neuralls.platform.storage.manifest_io import read_dataset_manifest


def _generate(config: DataConfigFile) -> Path:
    return process_config(config).directory


def test_a_pre_scaling_manifest_is_an_invalid_manifest_naming_its_scaling_block(
    data_config: DataConfigFile, rewrite_as_pre_scaling_manifest: Callable[[Path], None]
) -> None:
    dataset_dir = _generate(data_config)
    rewrite_as_pre_scaling_manifest(dataset_dir)

    with pytest.raises(InvalidDatasetManifestError) as error:
        read_dataset_manifest(dataset_dir)

    assert (error.value.dataset_dir, error.value.field) == (dataset_dir, "scaling")


def test_generation_rewrites_a_pre_scaling_dataset(
    data_config: DataConfigFile, rewrite_as_pre_scaling_manifest: Callable[[Path], None]
) -> None:
    dataset_dir = _generate(data_config)
    rewrite_as_pre_scaling_manifest(dataset_dir)

    _generate(data_config)

    assert read_dataset_manifest(dataset_dir).scaling.scaling == data_config.generation.scaling
