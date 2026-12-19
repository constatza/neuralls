"""In-memory predictor and adapter for torchalg's ``PredictorPort`` / ``PredictorAdapter``.

The adapter never reads a checkpoint: it hands out one ``FakePredictor`` per
``create_predictor`` call and keeps every predictor it made, so a test can
count loads and releases without a model on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torchalg.preconditioners.ports import ExtraInputPredictorPort, PredictorAdapter

IDENTITY_SCALE = 1.0
"""A predictor scaled by this returns the residual's values unchanged."""


@dataclass(slots=True)
class FakePredictor(ExtraInputPredictorPort):
    """Scales the residual by ``scale`` and counts its releases."""

    path: Path
    scale: float = IDENTITY_SCALE
    cleanups: int = 0

    @property
    def required_inputs(self) -> tuple[str, ...]:
        """The fake needs no tensor beyond the residual."""
        return ()

    def apply(self, residual: torch.Tensor, **extra_inputs: torch.Tensor) -> torch.Tensor:
        """Return ``scale * residual``, a new tensor."""
        del extra_inputs
        return residual * self.scale

    def cleanup(self) -> None:
        """Count the release; releasing twice is allowed, as the port requires."""
        self.cleanups += 1


@dataclass(slots=True)
class RecordingAdapter(PredictorAdapter):
    """Creates a ``FakePredictor`` for any checkpoint location and remembers it."""

    scale: float = IDENTITY_SCALE
    created: list[FakePredictor] = field(default_factory=list)

    def create_predictor(
        self,
        checkpoint_path: Path,
        config_path: Path | None = None,
        data_config_path: Path | None = None,
    ) -> FakePredictor:
        """Return a new predictor for ``checkpoint_path``; the path is never read."""
        del config_path, data_config_path
        predictor = FakePredictor(checkpoint_path, self.scale)
        self.created.append(predictor)
        return predictor
