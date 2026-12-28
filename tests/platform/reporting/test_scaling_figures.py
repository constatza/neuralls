"""The figures of a scaling analysis: what each panel draws, and the cards and index recorded."""

from __future__ import annotations

import tomllib
from dataclasses import asdict
from pathlib import Path

import pytest
from tests.environment_support import SESSION_MACHINE
from tests.scaling_support import CHEBYSHEV, JACOBI, completed, point_read

from neuralls.composition.assignments.scaling_report import analyse_scaling, figure_inputs
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.figure_metadata import CitedFile, FigureKind
from neuralls.platform.reporting.figure_recipes import ScalingFigureRecipe, scaling_recipes
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.scaling_figures import (
    ScalingFigureInputs,
    record_scaling_figures,
)
from neuralls.platform.reporting.scaling_panels import scaling_panels
from neuralls.platform.storage.facts_codec import encode_method_presentation
from neuralls.shared.digest import Digest
from neuralls.shared.runtime_environment import encode_machine
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import AnalysisId

SMALL = CaseConfigKey("ani-small", "default")
LARGE = CaseConfigKey("ani-large", "default")
METHODS_DIGEST = Digest("sha256:" + "a" * 64)
SYSTEMS_DIGEST = Digest("sha256:" + "b" * 64)
SCOPE = "scaling analysis 'dofs' over n = 100, 400"
ROUNDING = 9

type Nested = dict[str, Nested] | list[Nested] | tuple[Nested, ...] | float | int | str


def rounded(value: Nested) -> Nested:
    """``value`` with every float rounded, so a fitted slope compares as a whole value."""
    match value:
        case dict():
            return {key: rounded(entry) for key, entry in value.items()}
        case list() | tuple():
            return [rounded(entry) for entry in value]
        case float():
            return round(value, ROUNDING)
        case _:
            return value


@pytest.fixture
def inputs() -> ScalingFigureInputs:
    """Jacobi at 100 and 400 unknowns, Chebyshev at 100 only: a line and a single point."""
    reads = (
        point_read(SMALL, 100, (completed(JACOBI), completed(CHEBYSHEV))),
        point_read(LARGE, 400, (completed(JACOBI),)),
    )
    cited = (
        CitedFile("methods.toml", METHODS_DIGEST),
        CitedFile("systems.parquet", SYSTEMS_DIGEST),
    )
    return figure_inputs(AnalysisId("dofs"), reads, analyse_scaling(reads), (cited, cited))


def _recipe(kind: FigureKind) -> ScalingFigureRecipe:
    return next(recipe for recipe in scaling_recipes() if recipe.kind is kind)


def test_a_time_panel_draws_each_series_and_the_linear_reference_through_the_smallest_value(
    inputs: ScalingFigureInputs,
) -> None:
    """A series at one size is a line of one point; a panel with no line has no reference."""
    panels = scaling_panels(_recipe(FigureKind.TIME_VS_N), inputs.frame)

    assert rounded([asdict(panel) for panel in panels]) == [
        {
            "metric": MetricId.SETUP_S,
            "ylabel": "Mean setup time per matrix [s]",
            "lines": [],
            "reference": {},
        },
        {
            "metric": MetricId.SOLVE_S,
            "ylabel": "Mean solve-only time per system [s]",
            "lines": [
                {"series": 0, "sizes": [100], "values": [0.003]},
                {"series": 1, "sizes": [100, 400], "values": [0.001, 0.008]},
            ],
            "reference": {"exponent": 1.0, "sizes": [100, 400], "values": [0.001, 0.004]},
        },
    ]


def test_each_scaling_figure_is_recorded_with_its_card_and_the_index_lists_both(
    inputs: ScalingFigureInputs, notation: NotationPolicy, tmp_path: Path
) -> None:
    recorder = FigureRecorder(tmp_path, notation, SESSION_MACHINE)

    record_scaling_figures(recorder, inputs)
    recorder.write_analysis_index()

    def parsed(name: str) -> Nested:
        return rounded(tomllib.loads((tmp_path / name).read_text(encoding="utf-8")))

    report_files = {"methods.toml": METHODS_DIGEST, "systems.parquet": SYSTEMS_DIGEST}
    assert (parsed("time_vs_n.toml"), parsed("figure_index.toml")) == (
        {
            "stem": "time_vs_n",
            "files": ["time_vs_n.png"],
            "kind": "time_vs_n",
            "title": "Time against System Size",
            "metric_definition": _recipe(FigureKind.TIME_VS_N).metric_definition,
            "level": "analysis",
            "analysis": "dofs",
            "metrics": ["setup_s", "solve_s"],
            "statistic": "mean_over_systems",
            "reference_line": {"kind": "power_law", "exponent": 1.0},
            "scope": {"display": SCOPE},
            "series": [
                {
                    "series": 0,
                    "presentation": encode_method_presentation(completed(CHEBYSHEV).presentation),
                    "slopes": [
                        {"metric": "setup_s", "slope_status": "too_few_points", "n_points": 0},
                        {"metric": "solve_s", "slope_status": "too_few_points", "n_points": 1},
                    ],
                },
                {
                    "series": 1,
                    "presentation": encode_method_presentation(completed(JACOBI).presentation),
                    "slopes": [
                        {"metric": "setup_s", "slope_status": "too_few_points", "n_points": 0},
                        {
                            "metric": "solve_s",
                            "slope_status": "fitted",
                            "slope": 1.5,
                            "n_points": 2,
                        },
                    ],
                },
            ],
            "points": [
                {"point": 0, "experiment": "ani-small/default", "n_dofs": 100, "n_systems": 2},
                {"point": 1, "experiment": "ani-large/default", "n_dofs": 400, "n_systems": 2},
            ],
            "source": {
                "environment": dict(encode_machine(SESSION_MACHINE)),
                "reports": {
                    "ani-small/default": {
                        "path": "reports/ani-small/default",
                        "files": report_files,
                    },
                    "ani-large/default": {
                        "path": "reports/ani-large/default",
                        "files": report_files,
                    },
                },
            },
            "table": "series.parquet",
        },
        {
            "figures": [
                {
                    "paths": [f"{stem}.png"],
                    "card": f"{stem}.toml",
                    "kind": stem,
                    "level": "analysis",
                    "scope": SCOPE,
                }
                for stem in ("iterations_vs_n", "time_vs_n")
            ]
        },
    )
