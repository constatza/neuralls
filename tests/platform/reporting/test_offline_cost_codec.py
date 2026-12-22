"""A method's fit is stored as the ``[fit]`` table of its summary and read back typed."""

from __future__ import annotations

import math

import pytest

from neuralls.domain.solver.models.cost import (
    FitStage,
    Known,
    MeasuredFit,
    NotApplicable,
    Unavailable,
)
from neuralls.platform.reporting.offline_cost_codec import decode_fit_stage, encode_fit_stage
from neuralls.shared.types import CostProvenance, FitDevice

MEASURED = MeasuredFit(Known(0.5, 2048, CostProvenance.MEASURED), (0.4, 0.5, 0.6), FitDevice.CPU)


@pytest.mark.parametrize(
    ("fit", "payload"),
    [
        (NotApplicable(), {"status": "not_applicable"}),
        (
            Unavailable("the fit failed before any timed run"),
            {"status": "unavailable", "reason": "the fit failed before any timed run"},
        ),
        (
            MEASURED,
            {
                "status": "known",
                "seconds": 0.5,
                "provenance": "measured",
                "peak_bytes": 2048,
                "samples_seconds": [0.4, 0.5, 0.6],
                "device": "cpu",
            },
        ),
        (
            Known(12.5, None, CostProvenance.HISTORICAL),
            {"status": "known", "seconds": 12.5, "provenance": "historical"},
        ),
    ],
    ids=["not-applicable", "unavailable", "measured", "historical-training-wall-time"],
)
def test_a_fit_is_stored_with_only_the_fields_of_its_status_and_read_back(
    fit: FitStage, payload: dict[str, object]
) -> None:
    assert (encode_fit_stage(fit), decode_fit_stage(payload)) == (payload, fit)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"status": "free"},
        {"status": "unavailable"},
        {"status": "known", "seconds": 0.5, "provenance": "measured", "device": "cpu"},
        {
            "status": "known",
            "seconds": 0.5,
            "provenance": "measured",
            "samples_seconds": [0.5],
        },
        {
            "status": "known",
            "seconds": -1.0,
            "provenance": "measured",
            "samples_seconds": [0.5],
            "device": "cpu",
        },
        {
            "status": "known",
            "seconds": math.nan,
            "provenance": "measured",
            "samples_seconds": [0.5],
            "device": "cpu",
        },
        {
            "status": "known",
            "seconds": 0.5,
            "provenance": "measured",
            "peak_bytes": -3,
            "samples_seconds": [0.5],
            "device": "cpu",
        },
    ],
    ids=[
        "missing",
        "no-status",
        "unknown-status",
        "unavailable-without-reason",
        "measured-without-samples",
        "measured-without-device",
        "negative-seconds",
        "nan-seconds",
        "negative-peak",
    ],
)
def test_a_malformed_or_missing_fit_table_is_rejected(payload: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        decode_fit_stage(payload)


def test_a_bare_measured_fit_is_refused_since_a_live_fit_keeps_its_samples() -> None:
    with pytest.raises(ValueError):
        encode_fit_stage(Known(0.5, None, CostProvenance.MEASURED))
