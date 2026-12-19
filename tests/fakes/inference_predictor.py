"""In-memory ``InferencePredictorPort``: answers each batch through a given rule, records the batches."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from neuralls.domain.inference_ports import InferencePredictorPort

type FeatureBatch = dict[str, NDArray]
type Answer = Callable[[FeatureBatch], NDArray]


@dataclass(slots=True)
class FakeInferencePredictor(InferencePredictorPort):
    """Predicts each batch with ``answer`` and keeps a copy of every batch it saw."""

    answer: Answer
    seen_batches: list[FeatureBatch] = field(default_factory=list)

    @classmethod
    def seeded(cls, outputs: Sequence[NDArray]) -> FakeInferencePredictor:
        """Return the seeded outputs in order, one per batch; a batch past the last fails."""
        remaining = list(outputs)

        def next_output(feature_batch: FeatureBatch) -> NDArray:
            del feature_batch
            if not remaining:
                raise ValueError("No seeded prediction outputs remaining.")
            return remaining.pop(0)

        return cls(next_output)

    @classmethod
    def full_rank(cls, output_dim: int) -> FakeInferencePredictor:
        """Answer one nonzero row of width ``output_dim`` per sample, the rows of full rank.

        torchalg refuses an all-zero snapshot, and a POD fit needs independent rows.
        """

        def rows(feature_batch: FeatureBatch) -> NDArray:
            n_samples = next(iter(feature_batch.values())).shape[0]
            scale = np.arange(1, n_samples + 1, dtype=float)[:, None]
            modes = np.arange(1, output_dim + 1, dtype=float)[None, :] ** 2
            return scale * modes + np.eye(n_samples, output_dim)

        return cls(rows)

    def predict_batch(self, feature_batch: FeatureBatch) -> NDArray:
        """Record a copy of the batch, then answer it."""
        self.seen_batches.append({name: values.copy() for name, values in feature_batch.items()})
        return self.answer(feature_batch)

    def cleanup(self) -> None:
        """Nothing to release."""


def full_rank_predictor_factory(output_dim: int) -> Callable[[Path], FakeInferencePredictor]:
    """An ``inference_predictor_factory`` that ignores the checkpoint location."""

    def factory(checkpoint_path: Path) -> FakeInferencePredictor:
        del checkpoint_path
        return FakeInferencePredictor.full_rank(output_dim)

    return factory
