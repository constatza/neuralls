"""Prediction execution logic for inference workflow.

This module provides pure functions for running model predictions,
including batch processing and result collection.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from neuralls.domain.inference_ports import InferencePredictorPort
from neuralls.shared.device import track_resource_usage


def iterate_feature_batches(
    feature_arrays: dict[str, np.ndarray],
    batch_size: int,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield contiguous feature batches for streaming prediction.

    Args:
        feature_arrays: Feature arrays keyed by name.
        batch_size: Number of samples per batch.

    Yields:
        Batched feature dictionaries.
    """
    total = next(iter(feature_arrays.values())).shape[0]
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        yield {name: array[start:end] for name, array in feature_arrays.items()}


def collect_predictions(
    predictor: InferencePredictorPort,
    feature_arrays: dict[str, np.ndarray],
    batch_size: int,
    *,
    device: torch.device,
) -> tuple[list[np.ndarray], float]:
    """Run inference for every feature batch.

    Args:
        predictor: Batch predictor port implementation.
        feature_arrays: Feature arrays keyed by name.
        batch_size: Number of samples per batch.
        device: Device the predictor runs on; its peak memory is measured. The caller
            chooses it, so this use case reads no ambient device.

    Returns:
        Tuple of (predictions_list, duration_seconds) — the real wall-clock
        time spent in `predictor.predict_batch()` across every batch.

    Raises:
        ValueError: If predictor returns no predictions.
    """
    predictions: list[np.ndarray] = []
    with track_resource_usage(device) as usage:
        for batch in iterate_feature_batches(feature_arrays, batch_size):
            predictions.append(np.asarray(predictor.predict_batch(batch), dtype=np.float64))
    if not predictions:
        raise ValueError("Predictor returned no predictions.")
    return predictions, usage().wall_time_seconds


def stack_predictions(raw_predictions: list[np.ndarray]) -> np.ndarray:
    """Concatenate raw prediction batches into one array, preserving row shape.

    The result is not flattened, so per-row vectors stay intact, e.g. a POD snapshot ensemble
    of shape `(n_samples, n_dofs)`.

    Args:
        raw_predictions: List of batch prediction arrays from predictor.

    Returns:
        Concatenated prediction array, one row per input sample.
    """
    if not raw_predictions:
        raise ValueError("No predictions available to process.")

    normalized: list[np.ndarray] = []
    expected_tail_shape: tuple[int, ...] | None = None
    for prediction in raw_predictions:
        array = np.asarray(prediction, dtype=np.float64)
        if array.ndim == 0:
            array = array.reshape(1)
        if array.shape[0] == 0:
            raise ValueError("Predictor returned an empty prediction batch.")

        tail_shape = array.shape[1:]
        if expected_tail_shape is None:
            expected_tail_shape = tail_shape
        elif tail_shape != expected_tail_shape:
            raise ValueError(
                "Inconsistent prediction batch shapes: "
                f"expected trailing shape {expected_tail_shape}, got {tail_shape}"
            )

        normalized.append(array)

    return np.concatenate(normalized, axis=0)
