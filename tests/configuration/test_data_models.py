"""Tests for typed dataset configuration models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    SplitConfig,
)


@pytest.mark.parametrize("value", [0, -1])
def test_generation_write_batch_size_rejects_non_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(write_batch_size=value)


def test_ratios_that_exceed_the_dataset_are_rejected() -> None:
    with pytest.raises(ValueError):
        SplitConfig(test_ratio=0.7, val_ratio=0.4)


def test_replacement_true_is_rejected_by_config_validation() -> None:
    """replacement = true fails config validation.

    The config model does not know each strategy's kind, so the rejection covers
    generated and archive strategies alike.
    """
    with pytest.raises(ValidationError):
        GenerationConfig(replacement=True)


@pytest.mark.parametrize("matrix_format", ["csr", "dense"])
def test_data_config_checks_eigen_which_against_output_format(matrix_format: str) -> None:
    """The data config file rejects random selection only for CSR datasets."""
    raw = {
        "id": "eigen-check",
        "output": {"matrix_format": matrix_format},
        "generation": {
            "strategy": [
                {"name": "eigenvector_forward", "samples": 2, "which": "random"},
            ]
        },
    }
    if matrix_format == "csr":
        with pytest.raises(ValueError):
            DataConfigFile.model_validate(raw)
    else:
        DataConfigFile.model_validate(raw)
