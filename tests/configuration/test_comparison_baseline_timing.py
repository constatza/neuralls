"""``[comparison_baseline.timing]`` and ``fit_device``: defaults, parsing, and the repeat cap."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.experiments import ComparisonBaseline
from neuralls.shared.constants import MAX_TIMING_REPEATS
from neuralls.shared.timing import TimingRepeatPolicy, TimingStatistic
from neuralls.shared.types import FitDeviceSetting


def test_timing_table_is_parsed_into_the_policy() -> None:
    baseline = ComparisonBaseline.model_validate(
        {"timing": {"repeats": 3, "warmup": 1, "statistic": "min"}}
    )

    assert baseline.timing == TimingRepeatPolicy(repeats=3, warmup=1, statistic=TimingStatistic.MIN)


def test_repeats_beyond_the_cap_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ComparisonBaseline.model_validate({"timing": {"repeats": MAX_TIMING_REPEATS + 1}})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({}, FitDeviceSetting.AUTO),
        ({"fit_device": "auto"}, FitDeviceSetting.AUTO),
        ({"fit_device": "cpu"}, FitDeviceSetting.CPU),
        ({"fit_device": "cuda"}, FitDeviceSetting.CUDA),
    ],
    ids=["default-auto", "auto", "cpu", "cuda"],
)
def test_fit_device_defaults_to_auto_and_parses(
    raw: dict[str, str], expected: FitDeviceSetting
) -> None:
    assert ComparisonBaseline.model_validate(raw).fit_device is expected
