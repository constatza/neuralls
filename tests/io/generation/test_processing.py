"""Tests for typed generation processing entrypoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_timing import (
    FsGenerationTimingStore,
    read_dataset_timing,
)


def _write_solution_archive_config(tmp_path: Path, dataset_id: str) -> Path:
    """Create a minimal solution-archive config backed by local test files."""
    matrix_path = tmp_path / "matrix.txt"
    np.savetxt(matrix_path, np.eye(2))

    solutions_dir = tmp_path / "solutions"
    solutions_dir.mkdir()
    np.savetxt(solutions_dir / "solution_0.txt", np.array([1.0, 2.0]))

    config_path = tmp_path / f"{dataset_id}.toml"
    config_path.write_text(
        f"""
id = "{dataset_id}"

[source]
matrix_path = "{matrix_path.as_posix()}"
problem = "Test problem"
solutions_path = "{(solutions_dir / "solution_*.txt").as_posix()}"

[generation]
scaling = {{ kind = "gershgorin", dimension_factor = "sqrt_n" }}

[[generation.strategy]]
name = "solution_archive"
samples = -1
solutions_glob = "{(solutions_dir / "solution_*.txt").as_posix()}"

[output]
matrix_format = "dense"
""",
        encoding="utf-8",
    )
    return config_path


def test_process_data_from_config_end_to_end(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """The entrypoint builds a dataset under processed_dir and keeps its timing in the checkout."""
    config_path = _write_solution_archive_config(tmp_path, "end-to-end-dataset")
    checkout = CheckoutRoot(tmp_path / "checkout")
    output_dir = process_data_from_config(
        DatasetFile(config_path), neuralls_settings, FsGenerationTimingStore(checkout)
    )
    assert output_dir == neuralls_settings.processed_dir / "end-to-end-dataset"
    assert output_dir.exists()
    timing_path = tmp_path / "checkout" / "timings" / "datasets" / "end-to-end-dataset.toml"
    assert read_dataset_timing(timing_path).duration_seconds > 0
