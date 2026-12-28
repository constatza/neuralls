"""``[[analyses]]``: a scaling analysis names its experiments by key, and its unit holds only it."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.analyses import (
    ExperimentRefFormatError,
    RepeatedScalingPointError,
    ScalingAnalysis,
    ScalingPoint,
)
from neuralls.platform.config.models.experiments import CaseConfig, ScalingCaseComparesError
from neuralls.platform.config.units import UnknownAnalysisError, narrow_to_analysis
from neuralls.shared.types import AnalysisId
from tests.configuration.conftest import CaseParser

SMALL = CaseConfigKey("ani-16k", "default")
LARGE = CaseConfigKey("ani-64k", "default")
DOFS = AnalysisId("dofs")
MEMBERS = AnalysisId("members")
NOTATION = {"presentation": {"rendering": "plain"}}


def _scaling(analysis: AnalysisId, *experiments: object) -> dict[str, object]:
    return {
        "kind": "scaling",
        "id": analysis,
        "points": [{"experiment": experiment} for experiment in experiments],
    }


@pytest.fixture
def case(parse_case: CaseParser) -> CaseConfig:
    """A case of two scaling analyses over the same two experiments, with its own notation."""
    return parse_case(
        {
            "analyses": [_scaling(DOFS, str(SMALL), str(LARGE)), _scaling(MEMBERS, SMALL, LARGE)],
            "comparison_baseline": NOTATION,
        }
    )


def test_a_scaling_analysis_reads_each_experiment_as_its_case_config_key(case: CaseConfig) -> None:
    points = (ScalingPoint(experiment=SMALL), ScalingPoint(experiment=LARGE))

    assert case.analyses == [
        ScalingAnalysis(kind="scaling", id=DOFS, points=points),
        ScalingAnalysis(kind="scaling", id=MEMBERS, points=points),
    ]


def test_an_analysis_unit_holds_its_one_analysis_and_the_notation(
    case: CaseConfig, parse_case: CaseParser
) -> None:
    unit = narrow_to_analysis(case, MEMBERS)

    assert unit == parse_case(
        {"analyses": [_scaling(MEMBERS, str(SMALL), str(LARGE))], "comparison_baseline": NOTATION}
    )


def test_narrowing_to_an_analysis_the_case_lacks_names_the_ones_it_has(case: CaseConfig) -> None:
    with pytest.raises(UnknownAnalysisError) as raised:
        narrow_to_analysis(case, AnalysisId("absent"))

    assert (raised.value.analysis, raised.value.available) == ("absent", (DOFS, MEMBERS))


SYSTEMS = [{"id": "c", "matrix_dataset": "solutions", "rhs_source": {"kind": "gaussian"}}]


@pytest.mark.parametrize(
    ("raw", "error", "fields"),
    [
        (
            {"analyses": [_scaling(DOFS, "ani-16k", str(SMALL), str(LARGE))]},
            ExperimentRefFormatError,
            {"value": "ani-16k"},
        ),
        (
            {"analyses": [_scaling(DOFS, str(SMALL), str(LARGE), str(SMALL))]},
            RepeatedScalingPointError,
            {"analysis": DOFS, "experiment": SMALL},
        ),
        (
            {
                "datasets": [{"path": "datasets/solutions.toml"}],
                "comparisons": SYSTEMS,
                "analyses": [_scaling(DOFS, str(SMALL), str(LARGE))],
            },
            ScalingCaseComparesError,
            {"analyses": (DOFS,)},
        ),
    ],
    ids=["no-config-part", "repeated-experiment", "case-with-systems"],
)
def test_an_invalid_analysis_is_a_typed_load_error(
    parse_case: CaseParser,
    raw: dict[str, object],
    error: type[ValueError],
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError) as raised:
        parse_case(raw)

    [entry] = raised.value.errors()
    cause = entry["ctx"]["error"]
    assert type(cause) is error
    assert {name: getattr(cause, name) for name in fields} == fields


@pytest.mark.parametrize(
    ("raw", "error_type"),
    [
        ({"analyses": [_scaling(DOFS, str(SMALL))]}, "too_short"),
        (
            {"analyses": [_scaling(DOFS, "ani-16k/default/extra", str(SMALL), str(LARGE))]},
            "value_error",
        ),
        (
            {"analyses": [_scaling(DOFS, str(SMALL), str(LARGE))] * 2},
            "value_error",
        ),
    ],
    ids=["one-point", "three-segments", "repeated-id"],
)
def test_a_scaling_analysis_needs_two_points_whole_keys_and_its_own_id(
    parse_case: CaseParser, raw: dict[str, object], error_type: str
) -> None:
    with pytest.raises(ValidationError) as raised:
        parse_case(raw)

    assert [entry["type"] for entry in raised.value.errors()] == [error_type]
