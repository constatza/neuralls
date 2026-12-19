"""Tests for ``MatrixFormat`` and the ``[output].matrix_format`` config key."""

from __future__ import annotations

from neuralls.platform.config.models.data_models import OutputConfig
from neuralls.shared.types import MatrixFormat


def test_output_config_defaults_to_csr() -> None:
    """The default matrix format lives only in ``OutputConfig``."""
    assert OutputConfig().matrix_format is MatrixFormat.CSR
