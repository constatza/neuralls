"""Tests for typed dataset configuration models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.data_models import GenerationConfig


@pytest.mark.parametrize("value", [0, -1])
def test_generation_write_batch_size_rejects_non_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(write_batch_size=value)
