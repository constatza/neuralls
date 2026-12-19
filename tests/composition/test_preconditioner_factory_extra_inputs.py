"""Unit tests for factory threading of extra_input_names to NeuralPreconditioner.

Tests that the composition factory correctly passes extra_input_names from
NeuralPreconditionerConfig to the NeuralPreconditioner instance.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torchalg.preconditioners.implementations.neural import NeuralPreconditioner

from neuralls.composition.preconditioners.factory import create_preconditioner
from neuralls.platform.config.models.preconditioner import NeuralPreconditionerConfig
from tests.fakes.predictor import RecordingAdapter
from tests.loaders_support import cpu_loaders

# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def well_conditioned_matrix() -> torch.Tensor:
    """Well-conditioned 4x4 SPD matrix for testing."""
    return torch.diag(torch.tensor([4.0, 3.0, 2.0, 2.0], dtype=torch.float64))


@pytest.fixture
def mock_checkpoint() -> Path:
    """A checkpoint location that only the mock adapter sees, so no file exists there."""
    return Path("virtual/mock_checkpoint.ckpt")


@pytest.fixture
def mock_adapter() -> RecordingAdapter:
    """Create the recording adapter."""
    return RecordingAdapter()


# ==============================================================================
# Tests for extra_input_names Threading
# ==============================================================================


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ({}, ()),
        ({"extra_input_names": ("matrix",)}, ("matrix",)),
        (
            {"extra_input_names": ("matrix", "coordinates", "bc_mask")},
            ("matrix", "coordinates", "bc_mask"),
        ),
        ({"extra_input_names": ("first", "second", "third")}, ("first", "second", "third")),
    ],
    ids=["default-empty", "single", "multiple", "declaration-order"],
)
def test_factory_passes_extra_input_names_in_declaration_order(
    declared: dict[str, tuple[str, ...]],
    expected: tuple[str, ...],
    well_conditioned_matrix: torch.Tensor,
    mock_checkpoint: Path,
    mock_adapter: RecordingAdapter,
) -> None:
    """Factory forwards extra_input_names as declared, an empty tuple by default."""
    config = NeuralPreconditionerConfig(checkpoint_path=mock_checkpoint, **declared)

    precond = create_preconditioner(
        well_conditioned_matrix, config, loaders=cpu_loaders(adapter=mock_adapter)
    )

    assert isinstance(precond, NeuralPreconditioner)
    assert precond.extra_input_names == expected
    assert isinstance(precond.extra_input_names, tuple)
