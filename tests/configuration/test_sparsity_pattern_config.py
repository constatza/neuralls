"""The ``[output].sparsity_pattern`` key: default and accepted values."""

from __future__ import annotations

from neuralls.platform.config.models.data_models import OutputConfig
from neuralls.shared.digest import Cosmetic
from neuralls.shared.types import MatrixFormat


def test_sparsity_pattern_is_part_of_the_digest() -> None:
    """A value that changes the stored layout changes the dataset, so it is not Cosmetic."""
    field = OutputConfig.model_fields["sparsity_pattern"]
    assert not any(isinstance(item, Cosmetic) for item in field.metadata)


def test_output_config_defaults_to_csr() -> None:
    """The default matrix format lives only in ``OutputConfig``."""
    assert OutputConfig().matrix_format is MatrixFormat.CSR
