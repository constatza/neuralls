"""``[comparison_baseline]``: its split into compare, report and notation parts, timing and fit device."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.experiments import (
    CaseConfig,
    CompareSettings,
    ReportSettings,
)
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.models.presentation import ScientificLabelsConfig
from neuralls.shared.scientific_description.policy import RenderTarget
from neuralls.shared.system_scaling import NoScaling, RhsScaling
from neuralls.shared.timing import TimingRepeatPolicy, TimingStatistic
from neuralls.shared.types import FitDeviceSetting, PreconditionerName


@pytest.fixture
def full_baseline() -> dict[str, object]:
    """A ``[comparison_baseline]`` table that sets every field away from its default."""
    return {
        "rtol": 1.0e-4,
        "atol": 1.0e-12,
        "max_iterations": 50,
        "stopping_criterion": "residual_norm",
        "m_max": 7,
        "system_scaling": {"kind": "none"},
        "rhs_scaling": "unit",
        "preconditioners": [{"name": "jacobi", "type": "jacobi"}],
        "timing": {"repeats": 3, "warmup": 1, "statistic": "min"},
        "fit_device": "cpu",
        "reference_preconditioner": "jacobi",
        "figure_style": {"label_rotation_deg": 30},
        "presentation": {"rendering": "plain"},
    }


def test_baseline_table_parses_into_compare_report_and_notation_parts(
    full_baseline: dict[str, object],
) -> None:
    case = CaseConfig.model_validate({"comparison_baseline": full_baseline})

    assert case.compare == CompareSettings(
        rtol=1.0e-4,
        atol=1.0e-12,
        max_iterations=50,
        m_max=7,
        system_scaling=NoScaling(),
        rhs_scaling=RhsScaling.UNIT,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.JACOBI)],
        timing=TimingRepeatPolicy(repeats=3, warmup=1, statistic=TimingStatistic.MIN),
        fit_device=FitDeviceSetting.CPU,
    )
    assert case.report == ReportSettings(
        reference_preconditioner=PreconditionerName("jacobi"),
        figure_style=FigureStyleConfig(label_rotation_deg=30),
    )
    assert case.presentation == ScientificLabelsConfig(rendering=RenderTarget.PLAIN)


@pytest.mark.parametrize(
    ("raw", "location"),
    [
        ({"comparison_baseline": {"bogus": 1}}, ("comparison_baseline", "compare", "bogus")),
        ({"compare": {}}, ("compare",)),
    ],
    ids=["unknown-baseline-key", "compare-outside-the-baseline-table"],
)
def test_baseline_fields_are_read_only_from_the_baseline_table(
    raw: dict[str, object], location: tuple[str, ...]
) -> None:
    with pytest.raises(ValidationError) as error:
        CaseConfig.model_validate(raw)

    assert [entry["loc"] for entry in error.value.errors()] == [location]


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
    assert CompareSettings.model_validate(raw).fit_device is expected
