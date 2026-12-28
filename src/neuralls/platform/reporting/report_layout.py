"""Where a report directory holds what: one directory per scope, and the keys of its systems.

A report is written into one root directory, ``reports/<case>/<config>`` of the checkout. The
root is the scope of all matrix sets; each matrix set has the directory
``matrix_sets/<dataset>`` below it and each of its RHS types ``rhs_types/<recipe key>`` below
that. A scope's figures sit in its directory (method figures under ``method_figures/`` and
group figures under ``group_reports/``), its metrics in its ``metrics.toml``; a system has no
directory of its own: its figures sit under ``systems/<system key>/`` of its RHS type's
directory and its metrics are keyed ``system/<system key>/<metric>/<method>`` in that
directory's ``metrics.toml``. The root also holds ``figure_index.toml``, ``splits.toml``,
``methods.toml``, ``systems.parquet`` and ``run_names.toml``. Metric keys and directory names are MLflow-safe, so
publishing maps the tree onto runs one to one.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Final, assert_never

from neuralls.domain.solver.models.report_scope import (
    AllMatrixSets,
    MatrixSet,
    MatrixSetRhsType,
    ReportScope,
    System,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.report_metrics import (
    sanitize_metric_key_segment,
)
from neuralls.shared.rhs_recipe import RhsRecipe, recipe_key
from neuralls.shared.types import AnalysisId

ROOT_SCOPE_DIR: Final = PurePosixPath(".")
"""The directory of all matrix sets: the report's root."""


MATRIX_SETS_DIR: Final = "matrix_sets"
"""Directory holding one directory per matrix set."""


RHS_TYPES_DIR: Final = "rhs_types"
"""Directory of a matrix set holding one directory per RHS type."""


METHOD_FIGURE_DIR: Final = "method_figures"
"""Root directory holding every method's convergence figures."""


GROUP_REPORT_DIR: Final = "group_reports"
"""Directory of a scope holding its group figures, cards and tables."""


SYSTEM_DIR: Final = "systems"
"""Directory of an RHS type holding one subdirectory of figures per system."""


SYSTEM_METRIC_PREFIX: Final = "system"
"""First segment of every per-system metric key of an RHS type."""


REPORTS_DIRNAME: Final = "reports"
"""The checkout directory every case config's report directory lies under."""


SCALING_DIR: Final = "scaling"
"""Directory of a case's report location holding one directory per scaling analysis."""


def report_location(key: CaseConfigKey) -> PurePosixPath:
    """``reports/<case>/<config>``, relative to the checkout root."""
    return PurePosixPath(REPORTS_DIRNAME, key.case, key.config)


def scaling_location(key: CaseConfigKey, analysis: AnalysisId) -> PurePosixPath:
    """``reports/<case>/<config>/scaling/<analysis>``, relative to the checkout root.

    A case that declares an analysis compares nothing, so no report is written above it. Its
    tables and figure index lie at its root, and the figures of each RHS type under
    `rhs_type_directory` of it.
    """
    return report_location(key) / SCALING_DIR / analysis


def rhs_type_directory(recipe: RhsRecipe) -> PurePosixPath:
    """``rhs_types/<recipe key>``, the directory of one RHS type below what holds several."""
    return PurePosixPath(RHS_TYPES_DIR, sanitize_metric_key_segment(recipe_key(recipe)))


def system_key(scope: System) -> str:
    """The segment naming ``scope`` in its RHS type's directory and metric keys.

    It is the planned system id, unique per comparison; (matrix, RHS ordinal) is not, since
    two entries on one dataset and RHS recipe may differ only in seed, method or selection.
    The id comes from user config, so it is made safe and a ``/`` adds no level.
    """
    return sanitize_metric_key_segment(scope.system_id)


def scope_directory(scope: ReportScope) -> PurePosixPath:
    """The directory of ``scope``, relative to the report root."""
    match scope:
        case AllMatrixSets():
            return ROOT_SCOPE_DIR
        case MatrixSet(dataset=dataset):
            return PurePosixPath(MATRIX_SETS_DIR, sanitize_metric_key_segment(dataset))
        case MatrixSetRhsType(dataset=dataset, recipe=recipe):
            return scope_directory(MatrixSet(dataset)) / rhs_type_directory(recipe)
        case unreachable:
            assert_never(unreachable)
