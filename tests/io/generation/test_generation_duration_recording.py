"""Generation duration/memory are stamped on the manifest."""

from __future__ import annotations

from pathlib import Path

from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.storage.manifest_io import read_dataset_manifest


def test_a_build_stamps_its_duration_and_peak_memory(
    tmp_path: Path, source_spec: SourceSpec, dataset_spec: DatasetSpec
) -> None:
    dataset_dir_str = str(tmp_path / "dataset")
    build_test_dataset(source_spec, dataset_spec, dataset_dir_str)
    manifest = read_dataset_manifest(dataset_dir_str)
    assert manifest.generation_duration_seconds is not None
    assert manifest.generation_duration_seconds > 0
    assert manifest.generation_peak_memory_bytes is not None
    assert manifest.generation_peak_memory_bytes >= 0
