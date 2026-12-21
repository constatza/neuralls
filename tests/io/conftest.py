"""Fixtures shared by the io tests.

A one-matrix data config.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    OutputConfig,
    SourceConfig,
    StrategyConfig,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import DatasetFormat


@pytest.fixture
def spd_matrix_file(tmp_path: Path) -> Path:
    """A small symmetric positive-definite matrix on disk, as a generation source."""
    matrix = np.array(
        [
            [4.0, 1.0, 0.0, 0.0],
            [1.0, 4.0, 1.0, 0.0],
            [0.0, 1.0, 4.0, 1.0],
            [0.0, 0.0, 1.0, 4.0],
        ],
        dtype=np.float64,
    )
    sources = tmp_path / "sources"
    sources.mkdir()
    matrix_file = sources / "matrix.txt"
    np.savetxt(matrix_file, matrix)
    return matrix_file


@pytest.fixture
def make_data_config(spd_matrix_file: Path, tmp_path: Path) -> Callable[..., DataConfigFile]:
    """Factory for a resolved single-matrix `DataConfigFile` with overridable knobs."""

    def _make(
        *,
        dataset_id: str = "ds",
        seed: int = 42,
        matrix_path: Path | None = None,
        data_dir: Path | None = None,
        dataset_format: DatasetFormat = "hdf5",
    ) -> DataConfigFile:
        return DataConfigFile(
            id=dataset_id,
            source=SourceConfig(
                matrix_path=str(matrix_path or spd_matrix_file), problem="Test problem"
            ),
            generation=GenerationConfig(
                scaling=NoScaling(),
                shuffle=False,
                seed=seed,
                strategy=[StrategyConfig(name="neutral_ones", samples=1)],
            ),
            output=OutputConfig(
                data_dir=data_dir or tmp_path / "out", dataset_format=dataset_format
            ),
        )

    return _make


@pytest.fixture
def data_config(make_data_config: Callable[..., DataConfigFile]) -> DataConfigFile:
    """Default resolved data config."""
    return make_data_config()


@pytest.fixture
def rewrite_as_pre_scaling_manifest() -> Callable[[Path], None]:
    """Rewrite a dataset's manifest in the shape written before system scaling existed.

    The ``scaling`` block becomes the old ``normalization`` block and the provenance stores a
    ``normalization`` string instead of a ``scaling`` model, as on datasets already on disk.
    """

    def _rewrite(dataset_dir: Path) -> None:
        path = dataset_dir / DATASET_MANIFEST_FILENAME
        manifest = json.loads(path.read_text(encoding="utf-8"))
        scaling = manifest.pop("scaling")
        manifest["normalization"] = {
            "type": "matrix",
            "matrix_norm": scaling["matrix_norm"],
            "matrix_norm_type": scaling["matrix_norm_type"],
            "scale": {"spectral_radius_bound": 6.0, "dimension_scale": 2.0},
        }
        generation = manifest["provenance"]["generation"]
        generation.pop("scaling")
        generation["normalization"] = "matrix"
        path.write_text(json.dumps(manifest), encoding="utf-8")

    return _rewrite
