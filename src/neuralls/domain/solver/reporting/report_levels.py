"""The matrix-set-and-RHS-type, matrix-set and all-matrix-sets report levels, and the labels and keys they induce."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from neuralls.domain.solver.models.benchmark_events import SystemTag
from neuralls.domain.solver.models.labels import (
    AllMatrixSetsLabel,
    GroupLabel,
    MatrixSetLabel,
    MatrixSetRhsTypeLabel,
)
from neuralls.domain.solver.models.report_scope import (
    AllMatrixSets,
    MatrixSet,
    MatrixSetRhsType,
    ReportScope,
)
from neuralls.shared.rhs_recipe import RhsRecipe, recipe_key


class ReportLevelName(StrEnum):
    """What a report figure groups by, as persisted in a figure card and the figure index."""

    MATRIX_SET_RHS_TYPE = "matrix_set_rhs_type"
    MATRIX_SET = "matrix_set"
    ALL_MATRIX_SETS = "all_matrix_sets"
    METHOD = "method"
    SYSTEM = "system"
    ANALYSIS = "analysis"


@dataclass(frozen=True, slots=True)
class MatrixSetRhsTypeLevel:
    """Group by matrix set (the case's `matrix_dataset`) and RHS type: one homogeneous problem family per group."""


@dataclass(frozen=True, slots=True)
class MatrixSetLevel:
    """Group by matrix set, pooling that set's RHS types."""


@dataclass(frozen=True, slots=True)
class AllMatrixSetsLevel:
    """No keys: pool every system of every matrix set in the case."""


type ReportLevel = MatrixSetRhsTypeLevel | MatrixSetLevel | AllMatrixSetsLevel


def report_key(level: ReportLevel, tag: SystemTag) -> tuple[str, ...]:
    """The values of ``tag`` that select its report group at ``level``."""
    match level:
        case MatrixSetRhsTypeLevel():
            return (tag.dataset, recipe_key(tag.recipe))
        case MatrixSetLevel():
            return (tag.dataset,)
        case AllMatrixSetsLevel():
            return ()


def level_name(label: GroupLabel) -> ReportLevelName:
    """The persisted name of the level that produced ``label``."""
    match label:
        case MatrixSetRhsTypeLabel():
            return ReportLevelName.MATRIX_SET_RHS_TYPE
        case MatrixSetLabel():
            return ReportLevelName.MATRIX_SET
        case AllMatrixSetsLabel():
            return ReportLevelName.ALL_MATRIX_SETS
        case _ as unreachable:
            assert_never(unreachable)


def level_of_scope(scope: ReportScope) -> ReportLevelName:
    """The persisted name of the level ``scope`` belongs to."""
    match scope:
        case AllMatrixSets():
            return ReportLevelName.ALL_MATRIX_SETS
        case MatrixSet():
            return ReportLevelName.MATRIX_SET
        case MatrixSetRhsType():
            return ReportLevelName.MATRIX_SET_RHS_TYPE
        case _ as unreachable:
            assert_never(unreachable)


def label_for_tags(level: ReportLevel, tags: Sequence[SystemTag]) -> GroupLabel:
    """The label of the group ``tags`` make up (all must share one `report_key`).

    Used for a group nothing was measured in, which `report_level` never sees.
    """
    mixture = sorted_recipes({tag.recipe for tag in tags})
    first = tags[0]
    match level:
        case MatrixSetRhsTypeLevel():
            return MatrixSetRhsTypeLabel(dataset=first.dataset, recipe=first.recipe)
        case MatrixSetLevel():
            return MatrixSetLabel(dataset=first.dataset, mixture_of=mixture)
        case AllMatrixSetsLevel():
            return AllMatrixSetsLabel(mixture_of=mixture)


def sorted_recipes(recipes: Iterable[RhsRecipe]) -> tuple[RhsRecipe, ...]:
    """The distinct ``recipes`` in machine-key order."""
    return tuple(sorted(set(recipes), key=recipe_key))
