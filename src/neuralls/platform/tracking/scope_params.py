"""MLflow params naming the scope a report run covers.

Only facts constant over every figure of the run are params; anything that can differ
between figures of one run (kind, metric, solver settings) lives in the figure cards.
"""

from __future__ import annotations

from typing import assert_never

from neuralls.domain.solver.models.report_scope import (
    AllMatrixSets,
    MatrixSet,
    MatrixSetRhsType,
    ReportScope,
)
from neuralls.domain.solver.reporting.report_levels import level_of_scope
from neuralls.shared.rhs_recipe import recipe_key

REPORT_LEVEL_KEY = "report_level"
"""The param, and the tag, holding the report level a report run covers."""

PARAM_DATASET_ID = "dataset_id"
PARAM_RECIPE_KEY = "recipe_key"


def scope_params(scope: ReportScope) -> dict[str, str]:
    """The scope identity of a report run, as MLflow param values."""
    level = {REPORT_LEVEL_KEY: level_of_scope(scope).value}
    match scope:
        case AllMatrixSets():
            return level
        case MatrixSet(dataset=dataset):
            return {**level, PARAM_DATASET_ID: str(dataset)}
        case MatrixSetRhsType(dataset=dataset, recipe=recipe):
            return {
                **level,
                PARAM_DATASET_ID: str(dataset),
                PARAM_RECIPE_KEY: str(recipe_key(recipe)),
            }
        case unreachable:
            assert_never(unreachable)
