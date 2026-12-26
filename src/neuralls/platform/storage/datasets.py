"""Compatibility facade for manifest-driven dataset storage helpers."""

from __future__ import annotations

import shutil

import zarr

from neuralls.platform.storage.dataset_readers import (
    DatasetArtifacts,
    load_dense_training_arrays,
    load_matrix_dense_sample,
    read_training_sample_count,
    resolve_dataset_artifacts,
)
from neuralls.platform.storage.manifest import (
    DatasetArtifact,
    DatasetManifest,
    DatasetScaling,
)
from neuralls.platform.storage.manifest_io import load_dataset_manifest, read_dataset_manifest

__all__ = [
    "DatasetArtifact",
    "DatasetArtifacts",
    "DatasetManifest",
    "DatasetScaling",
    "load_dataset_manifest",
    "load_dense_training_arrays",
    "load_matrix_dense_sample",
    "read_dataset_manifest",
    "read_training_sample_count",
    "resolve_dataset_artifacts",
    "shutil",
    "zarr",
]
