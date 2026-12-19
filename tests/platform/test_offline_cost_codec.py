"""The offline cost is stored as one table per stage and read back as the same typed stages."""

from __future__ import annotations

import math

import pytest

from neuralls.domain.solver.models.cost import (
    NO_OFFLINE_COST,
    FitFolds,
    Known,
    MeasuredFit,
    NotApplicable,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.platform.reporting.offline_cost_codec import (
    decode_offline_cost,
    encode_offline_cost,
)
from neuralls.shared.types import CostProvenance, FitDevice

POD_SHARE = TrainShare(0.9, FitFolds.TRAIN)
NEURAL_SHARE = TrainShare(0.8, FitFolds.TRAIN_AND_VALIDATION)

OFFLINE_COSTS = (
    NO_OFFLINE_COST,
    OfflineStages(
        TrainShareOfGeneration(Known(8.5, 1024, CostProvenance.HISTORICAL), POD_SHARE),
        NotApplicable(),
    ),
    OfflineStages(
        TrainShareOfGeneration(Known(0.0, 7, CostProvenance.MEASURED), POD_SHARE),
        Unavailable("no recorded training run"),
    ),
    OfflineStages(Unavailable("no manifest"), Unavailable("run gone cannot be read")),
    OfflineStages(
        TrainShareOfGeneration(Known(10.0, None, CostProvenance.HISTORICAL), NEURAL_SHARE),
        Known(90.25, None, CostProvenance.HISTORICAL),
    ),
    OfflineStages(
        NotApplicable(),
        MeasuredFit(Known(0.5, 2048, CostProvenance.MEASURED), (0.4, 0.5, 0.6), FitDevice.CPU),
    ),
)


@pytest.mark.parametrize("offline", OFFLINE_COSTS)
def test_an_offline_cost_is_read_back_as_written(offline: OfflineStages) -> None:
    assert decode_offline_cost(encode_offline_cost(offline)) == offline


@pytest.mark.parametrize(
    ("offline", "payload"),
    [
        (
            OfflineStages(
                TrainShareOfGeneration(Known(8.5, 1024, CostProvenance.HISTORICAL), POD_SHARE),
                Unavailable("no recorded training run"),
            ),
            {
                "generation": {
                    "status": "known",
                    "dataset_seconds": 8.5,
                    "train_share": 0.9,
                    "fit_folds": "train",
                    "provenance": "historical",
                    "peak_bytes": 1024,
                },
                "fit": {"status": "unavailable", "reason": "no recorded training run"},
            },
        ),
        (
            OfflineStages(
                Unavailable("manifest has no duration"),
                Known(90.25, None, CostProvenance.HISTORICAL),
            ),
            {
                "generation": {"status": "unavailable", "reason": "manifest has no duration"},
                "fit": {"status": "known", "seconds": 90.25, "provenance": "historical"},
            },
        ),
        (
            NO_OFFLINE_COST,
            {"generation": {"status": "not_applicable"}, "fit": {"status": "not_applicable"}},
        ),
    ],
    ids=["known-generation-unavailable-fit", "unavailable-generation-known-fit", "not-applicable"],
)
def test_a_stage_is_stored_with_its_status_and_only_the_fields_of_that_status(
    offline: OfflineStages, payload: dict[str, dict[str, object]]
) -> None:
    assert encode_offline_cost(offline) == payload


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"generation": {"status": "not_applicable"}},
        {"generation": {"status": "not_applicable"}, "fit": "known"},
        {"generation": {"status": "free"}, "fit": {"status": "not_applicable"}},
        {
            "generation": {
                "status": "known",
                "dataset_seconds": 1.0,
                "train_share": 1.0,
                "fit_folds": "train",
                "provenance": "guessed",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "train_share": 1.0,
                "fit_folds": "train",
                "provenance": "historical",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "dataset_seconds": -1.0,
                "train_share": 1.0,
                "fit_folds": "train",
                "provenance": "historical",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "dataset_seconds": math.nan,
                "train_share": 1.0,
                "fit_folds": "train",
                "provenance": "historical",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "dataset_seconds": 1.0,
                "train_share": 1.0,
                "fit_folds": "train",
                "provenance": "historical",
                "peak_bytes": -3,
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {"status": "known", "seconds": 1.0, "provenance": "historical"},
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "dataset_seconds": 1.0,
                "train_share": 0.9,
                "provenance": "historical",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "dataset_seconds": 1.0,
                "train_share": 1.5,
                "fit_folds": "train",
                "provenance": "historical",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {
                "status": "known",
                "dataset_seconds": 1.0,
                "fit_folds": "train",
                "provenance": "historical",
            },
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {"status": "unavailable"},
            "fit": {"status": "not_applicable"},
        },
        {
            "generation": {"status": "not_applicable"},
            "fit": {"status": "known", "seconds": 0.5, "provenance": "measured", "device": "cpu"},
        },
        {
            "generation": {"status": "not_applicable"},
            "fit": {
                "status": "known",
                "seconds": 0.5,
                "provenance": "measured",
                "samples_seconds": [0.5],
            },
        },
    ],
)
def test_a_malformed_or_missing_offline_block_is_rejected(payload: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        decode_offline_cost(payload)


def test_a_known_fit_stage_must_be_historical_not_a_measurement() -> None:
    measured_known = OfflineStages(NotApplicable(), Known(0.5, None, CostProvenance.MEASURED))

    with pytest.raises(ValueError):
        encode_offline_cost(measured_known)
