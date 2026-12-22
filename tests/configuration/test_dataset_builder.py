"""Tests for lower-case dataset runtime helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dlkit.infrastructure.config.job_config import TrainingJobConfig

from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.platform.config.models.dataset import (
    with_dataset_arrays,
)

TRAINER_ROOT = Path(
    __file__
).parent  # dlkit requires an existing directory; nothing is written there


def _build_training_job(*, dataset_name: str = "FlexibleDataset") -> TrainingJobConfig:
    return TrainingJobConfig.model_validate(
        {
            "run": {"type": "train", "seed": 42},
            "model": {"name": "LinearModel", "module_path": "dlkit.nn"},
            "data": {
                "name": dataset_name,
                "features": [],
                "targets": [],
                "module": {"name": "ArrayDataModule"},
            },
            "training": {
                "trainer": {
                    "max_epochs": 1,
                    "default_root_dir": str(TRAINER_ROOT),
                }
            },
        }
    )


@pytest.fixture
def sample_rhs_array() -> np.ndarray:
    return np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)


@pytest.fixture
def sample_solutions_array() -> np.ndarray:
    return np.array([[0.5, 0.3], [0.2, 0.8]], dtype=np.float64)


@pytest.fixture
def sample_matrix_array() -> np.ndarray:
    return np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)


def test_with_dataset_arrays_sets_features_and_targets_on_a_copy(
    sample_rhs_array: np.ndarray, sample_solutions_array: np.ndarray
) -> None:
    settings = _build_training_job()
    contract = default_training_dataset_contract()

    updated = with_dataset_arrays(
        settings,
        sample_rhs_array,
        sample_solutions_array,
        primary_input_name=contract.primary_input_name,
        target_name=contract.target_name,
        matrix_input_name=contract.matrix_input_name,
    )

    assert ([f.name for f in updated.data.features], [t.name for t in updated.data.targets]) == (
        ["x"],
        ["y"],
    )
    assert (settings.data.features, settings.data.targets) == ((), ())


def test_with_dataset_arrays_gives_a_graph_dataset_its_matrix(
    sample_rhs_array: np.ndarray,
    sample_solutions_array: np.ndarray,
    sample_matrix_array: np.ndarray,
) -> None:
    contract = default_training_dataset_contract()

    updated = with_dataset_arrays(
        _build_training_job(dataset_name="GraphDataset"),
        sample_rhs_array,
        sample_solutions_array,
        sample_matrix_array,
        primary_input_name=contract.primary_input_name,
        target_name=contract.target_name,
        matrix_input_name=contract.matrix_input_name,
    )

    assert any(f.name == "matrix" for f in updated.data.features)
