"""Content digests of generated datasets, and manifests written before system scaling.

Copies, renames and format changes of the *stored* arrays never change the content digest.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from neuralls.composition.generation.processing import process_config
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.storage.dataset_digest import dataset_content_digest
from neuralls.platform.storage.manifest import InvalidDatasetManifestError
from neuralls.platform.storage.manifest_io import read_dataset_manifest
from neuralls.shared.types import DatasetFormat


def _generate(config: DataConfigFile) -> Path:
    return process_config(config, np.loadtxt(config.source.matrix_path)).directory


def test_copied_dataset_has_the_same_content_digest(
    generated_dataset_dir: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(generated_dataset_dir, copy, copy_function=shutil.copyfile)

    assert dataset_content_digest(copy) == dataset_content_digest(generated_dataset_dir)


def test_content_digest_is_identical_across_formats(
    tmp_path: Path, build_in: Callable[[Path, DatasetFormat], Path]
) -> None:
    digests = {
        fmt: dataset_content_digest(build_in(tmp_path / f"as_{fmt}", fmt))
        for fmt in ("hdf5", "zarr")
    }

    assert len(set(digests.values())) == 1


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
