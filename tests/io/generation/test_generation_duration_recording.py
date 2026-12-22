"""A build measures its own duration and peak memory and returns them with the dataset."""

from __future__ import annotations

from pathlib import Path

from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.specs import DatasetSpec, SourceSpec


def test_a_build_returns_its_duration_and_peak_memory(
    tmp_path: Path, source_spec: SourceSpec, dataset_spec: DatasetSpec
) -> None:
    timing = build_test_dataset(source_spec, dataset_spec, str(tmp_path / "dataset")).timing

    assert timing.wall_time_seconds > 0
    assert timing.peak_memory_bytes >= 0
