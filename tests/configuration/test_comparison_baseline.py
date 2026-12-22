"""``[comparison_baseline]``: its split into compare, report and notation parts, timing and fit device."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.domain.benchmarking.selection import ConfiguredReference, NoReferenceConfigured
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    CompareSettings,
    ComparisonBaselineKeyClashError,
    ReportSettings,
    UnknownComparisonBaselineKeysError,
    comparison_baseline_table,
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
        reference_preconditioner=ConfiguredReference(PreconditionerName("jacobi")),
        figure_style=FigureStyleConfig(label_rotation_deg=30),
    )
    assert case.presentation == ScientificLabelsConfig(rendering=RenderTarget.PLAIN)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"compare": {}}, (("compare",), "extra_forbidden")),
        ({"comparison_baseline": 1}, ((), "value_error")),
        (
            {"comparison_baseline": {"reference_preconditioner": ""}},
            (("comparison_baseline", "report", "reference_preconditioner"), "value_error"),
        ),
    ],
    ids=["compare-outside-the-baseline-table", "baseline-not-a-table", "empty-reference"],
)
def test_baseline_fields_are_read_only_from_a_valid_baseline_table(
    raw: dict[str, object], error: tuple[tuple[str, ...], str]
) -> None:
    with pytest.raises(ValidationError) as raised:
        CaseConfig.model_validate(raw)

    assert [(entry["loc"], entry["type"]) for entry in raised.value.errors()] == [error]


def test_unknown_baseline_keys_are_one_error_naming_every_valid_key() -> None:
    with pytest.raises(ValidationError) as raised:
        CaseConfig.model_validate({"comparison_baseline": {"rtol": 1.0e-3, "bogus": 1}})

    [entry] = raised.value.errors()
    cause = entry["ctx"]["error"]
    assert isinstance(cause, UnknownComparisonBaselineKeysError)
    assert (cause.unknown, cause.valid) == (
        ["bogus"],
        sorted({*CompareSettings.model_fields, *ReportSettings.model_fields, "presentation"}),
    )


@pytest.mark.parametrize(
    ("compare", "report", "shared"),
    [
        ({"rtol": 1.0e-4}, {"rtol": 1.0e-3}, ["rtol"]),
        ({"presentation": {}}, {}, ["presentation"]),
    ],
    ids=["compare-and-report", "notation"],
)
def test_joining_baseline_parts_that_share_a_key_is_an_error(
    compare: dict[str, object], report: dict[str, object], shared: list[str]
) -> None:
    with pytest.raises(ComparisonBaselineKeyClashError) as raised:
        comparison_baseline_table(compare, report, {})

    assert raised.value.keys == shared


def test_an_absent_reference_is_no_reference_configured() -> None:
    assert CaseConfig.model_validate({}).report.reference_preconditioner == NoReferenceConfigured()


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
