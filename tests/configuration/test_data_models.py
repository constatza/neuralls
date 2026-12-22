"""Tests for typed dataset configuration models."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
)


def test_replacement_true_is_rejected_by_config_validation() -> None:
    """replacement = true fails config validation.

    The config model does not know each strategy's kind, so the rejection covers
    generated and archive strategies alike.
    """
    with pytest.raises(ValidationError):
        GenerationConfig(replacement=True)


def test_data_config_rejects_random_eigen_selection_only_for_csr() -> None:
    def raw(matrix_format: str) -> dict[str, Any]:
        return {
            "id": "eigen-check",
            "output": {"matrix_format": matrix_format},
            "generation": {
                "strategy": [{"name": "eigenvector_forward", "samples": 2, "which": "random"}]
            },
        }

    DataConfigFile.model_validate(raw("dense"))
    with pytest.raises(ValueError):
        DataConfigFile.model_validate(raw("csr"))
