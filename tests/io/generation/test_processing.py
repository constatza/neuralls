"""Tests for typed generation processing entrypoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

from neuralls.composition.comparison.method_data_origin import InlineFit
from neuralls.composition.comparison.postprocessing.generation_share import generation_share
from neuralls.composition.generation import process_data
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.domain.solver.models.cost import TrainShareOfGeneration
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_timing import (
    FsGenerationTimingStore,
    read_dataset_timing,
)
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId

ONES_DATASET = DatasetId("ones-dataset")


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


@pytest.fixture
def ones_config(tmp_path: Path) -> Path:
    """A ten-row dataset config whose default split leaves train rows."""
    matrix_path = tmp_path / "matrix.txt"
    np.savetxt(matrix_path, 2.0 * np.eye(2))
    config_path = tmp_path / f"{ONES_DATASET}.toml"
    config_path.write_text(
        f"""
id = "{ONES_DATASET}"

[source]
matrix_path = "{matrix_path.as_posix()}"
problem = "Test problem"

[generation]
scaling = {{ kind = "none" }}

[[generation.strategy]]
name = "neutral_ones"
samples = 10

[output]
matrix_format = "dense"
""",
        encoding="utf-8",
    )
    return config_path


def test_a_fit_on_a_generated_dataset_is_charged_its_generation(
    ones_config: Path, neuralls_settings: NeurallsSettings
) -> None:
    """Generation keeps the timing under the key the report reads it by."""
    timings = InMemoryGenerationTimingStore()
    dataset_dir = process_data_from_config(DatasetFile(ones_config), neuralls_settings, timings)
    origin = InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir))

    cost = generation_share(origin, FS_SPLIT_STORE, timings)

    assert isinstance(cost, TrainShareOfGeneration)


def test_a_failed_regeneration_leaves_no_timing(
    ones_config: Path, neuralls_settings: NeurallsSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build that fails part-way never leaves the previous generation's timing behind."""
    timings = InMemoryGenerationTimingStore({ONES_DATASET: ResourceUsage(1.0, 0)})

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("build failed")

    monkeypatch.setattr(process_data, "process_config", _fail)

    with pytest.raises(RuntimeError):
        process_data_from_config(DatasetFile(ones_config), neuralls_settings, timings)
    assert ONES_DATASET not in timings.timings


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
    match read_dataset_timing(timing_path):
        case ResourceUsage(wall_time_seconds=seconds):
            assert seconds > 0
        case unrecorded:
            pytest.fail(f"generation kept no measured timing: {unrecorded}")
