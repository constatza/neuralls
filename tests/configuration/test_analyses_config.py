"""``[[analyses]]``: a scaling analysis names its experiments by key, and its unit holds only it."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from neuralls.platform.config.analysis_units import UnknownAnalysisError, narrow_to_analysis
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case_file import parse_case_file
from neuralls.platform.config.models.analyses import (
    ExperimentRefFormatError,
    RepeatedScalingPointError,
    ScalingAnalysis,
    ScalingPoint,
)
from neuralls.platform.config.models.case_file import (
    AnalysisCaseExperimentError,
    CaseFile,
    RepeatedAnalysisIdError,
)
from neuralls.shared.types import AnalysisId
from tests.comparison_support import (
    VIRTUAL_CASE_PATH,
    VIRTUAL_HOME,
    dataset_config_named_by_stem,
    virtual_settings,
)

type CaseFileParser = Callable[[dict[str, object]], CaseFile]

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
def parse_case_file_in_memory() -> CaseFileParser:
    """Parse a raw case file mapping in memory, each dataset's id being its file's stem."""
    ctx = ConfigContext(
        config_path=VIRTUAL_CASE_PATH, settings=virtual_settings(), home_dir=VIRTUAL_HOME
    )
    return lambda raw: parse_case_file(raw, ctx, dataset_config_named_by_stem)


@pytest.fixture
def case(parse_case_file_in_memory: CaseFileParser) -> CaseFile:
    """A case of two scaling analyses over the same two experiments, with its own notation."""
    return parse_case_file_in_memory(
        {
            "analyses": [_scaling(DOFS, str(SMALL), str(LARGE)), _scaling(MEMBERS, SMALL, LARGE)],
            "comparison_baseline": NOTATION,
        }
    )


def test_a_scaling_analysis_reads_each_experiment_as_its_case_config_key(case: CaseFile) -> None:
    points = (ScalingPoint(experiment=SMALL), ScalingPoint(experiment=LARGE))

    assert case.analyses == (
        ScalingAnalysis(kind="scaling", id=DOFS, points=points),
        ScalingAnalysis(kind="scaling", id=MEMBERS, points=points),
    )


def test_an_analysis_unit_holds_its_one_analysis_and_the_notation(
    case: CaseFile, parse_case_file_in_memory: CaseFileParser
) -> None:
    unit = narrow_to_analysis(case, MEMBERS)

    assert unit == parse_case_file_in_memory(
        {"analyses": [_scaling(MEMBERS, str(SMALL), str(LARGE))], "comparison_baseline": NOTATION}
    )


def test_narrowing_to_an_analysis_the_case_lacks_names_the_ones_it_has(case: CaseFile) -> None:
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
            AnalysisCaseExperimentError,
            {"analyses": (DOFS,), "tables": ("comparisons",)},
        ),
        (
            {
                "datasets": [{"path": "datasets/solutions.toml"}],
                "jobs": [{"id": "net", "path": "jobs/net.toml"}],
                "assignments": [{"id": "a", "job": "net", "dataset": "solutions"}],
                "analyses": [_scaling(DOFS, str(SMALL), str(LARGE))],
            },
            AnalysisCaseExperimentError,
            {"analyses": (DOFS,), "tables": ("assignments",)},
        ),
        (
            {"analyses": [_scaling(DOFS, str(SMALL), str(LARGE))] * 2},
            RepeatedAnalysisIdError,
            {"analysis": DOFS},
        ),
    ],
    ids=[
        "no-config-part",
        "repeated-experiment",
        "case-with-systems",
        "case-with-assignments",
        "repeated-id",
    ],
)
def test_an_invalid_analysis_is_a_typed_load_error(
    parse_case_file_in_memory: CaseFileParser,
    raw: dict[str, object],
    error: type[ValueError],
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError) as raised:
        parse_case_file_in_memory(raw)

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
            {"analyses": [_scaling(DOFS, str(SMALL), str(LARGE))], "analysis": []},
            "extra_forbidden",
        ),
    ],
    ids=["one-point", "three-segments", "unknown-key"],
)
def test_a_case_file_needs_two_points_whole_keys_and_only_known_tables(
    parse_case_file_in_memory: CaseFileParser, raw: dict[str, object], error_type: str
) -> None:
    with pytest.raises(ValidationError) as raised:
        parse_case_file_in_memory(raw)

    assert [entry["type"] for entry in raised.value.errors()] == [error_type]
