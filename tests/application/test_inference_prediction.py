"""Batch prediction over an in-memory predictor."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from numpy.testing import assert_array_equal
from tests.fakes.inference_predictor import FakeInferencePredictor

from neuralls.application.inference.prediction import collect_predictions, stack_predictions

_CPU = torch.device("cpu")


@pytest.fixture
def features() -> dict[str, np.ndarray]:
    return {
        "x": np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]),
        "rhs": np.array([[10.0], [20.0], [30.0], [40.0], [50.0]]),
    }


def test_predictions_are_collected_in_batch_order(features: dict[str, np.ndarray]) -> None:
    outputs = [np.array([[10.0], [11.0]]), np.array([[12.0], [13.0]]), np.array([[14.0]])]
    predictor = FakeInferencePredictor.seeded(outputs)

    batches, duration_s = collect_predictions(predictor, features, 2, device=_CPU)

    assert_array_equal(
        stack_predictions(batches), np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
    )
    assert [batch["rhs"].ravel().tolist() for batch in predictor.seen_batches] == [
        [10.0, 20.0],
        [30.0, 40.0],
        [50.0],
    ]
    # A real wall-clock measurement of the predictor calls, not a hardcoded 0.0.
    assert duration_s > 0.0


def test_scalar_batches_stack_to_one_row_each() -> None:
    assert_array_equal(
        stack_predictions([np.array(1.5), np.array(2.5)]).ravel(), np.array([1.5, 2.5])
    )


def test_batches_of_different_shapes_are_refused() -> None:
    with pytest.raises(ValueError):
        stack_predictions([np.array([[1.0], [2.0]]), np.array([3.0, 4.0])])


def test_an_empty_prediction_stream_is_refused() -> None:
    with pytest.raises(ValueError):
        collect_predictions(
            FakeInferencePredictor.seeded([]), {"x": np.empty((0, 1))}, 2, device=_CPU
        )
