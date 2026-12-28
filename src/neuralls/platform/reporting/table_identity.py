"""The identity columns of the tables a report stores for a reader outside neuralls.

Such a reader redraws figures and builds tables from the parquet files, and must never parse a
method id or a directory name. So every table states, as typed columns, the matrix set and the
right-hand-side class its rows stand for, the facts of each row's method and, where a row is an
aggregate over systems, how many systems the method planned and converged on. `TableColumns`
names those columns for the figure index, so a reader finds them without opening the table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, assert_never

import polars as pl

from neuralls.domain.presentation.fact_columns import (
    FactColumn,
    MethodFactTable,
    method_fact_table,
)
from neuralls.domain.presentation.methods import ConfiguredMethodPresentation
from neuralls.domain.solver.models.labels import (
    AllMatrixSetsLabel,
    GroupLabel,
    MatrixSetLabel,
    MatrixSetRhsTypeLabel,
)
from neuralls.domain.solver.reporting.observations import Outcome
from neuralls.shared.rhs_recipe import recipe_key
from neuralls.shared.types import PreconditionerName

MATRIX_SET_COLUMN: Final = "matrix_set"
"""The matrix set the table's group lies in; null where the group pools several."""

RHS_CLASS_COLUMN: Final = "rhs_class"
"""The recipe key of the group's right-hand-side class; null where the group pools several."""

N_PLANNED_SYSTEMS_COLUMN: Final = "n_planned_systems"
"""The systems of the group the row's method planned."""

N_CONVERGED_SYSTEMS_COLUMN: Final = "n_converged_systems"
"""The systems of the group the row's method converged on."""

COUNT_COLUMNS: Final = (N_PLANNED_SYSTEMS_COLUMN, N_CONVERGED_SYSTEMS_COLUMN)

REFERENCE_PREFIX: Final = "reference_"
"""Prefix of the fact columns of the method a row compares its own against."""

OBSERVATION_METHOD_COLUMN: Final = "method"
OBSERVATION_MATRIX_SET_COLUMN: Final = "dataset"
OBSERVATION_RHS_CLASS_COLUMN: Final = "recipe"
"""The observation view states the matrix set and the class of every system itself."""


@dataclass(frozen=True, slots=True)
class OneMethod:
    """A table whose rows each stand for one method, named in ``method``."""

    method: str


@dataclass(frozen=True, slots=True)
class MethodPair:
    """A table whose rows each compare ``method`` against ``reference``."""

    method: str
    reference: str


type MethodKeys = OneMethod | MethodPair


@dataclass(frozen=True, slots=True)
class TableColumns:
    """Which columns of a stored table hold its identity.

    Attributes:
        method: The column holding the method's key, which only joins tables of one report.
        matrix_set: The column holding the matrix set.
        rhs_class: The column holding the recipe key of the right-hand-side class.
        facts: The fact columns of ``method``.
        reference_facts: The fact columns of the method compared against; empty when a row
            stands for one method.
        counts: The planned and converged system counts; empty when a row is no aggregate over
            the group's systems or the table states them under its own names.
    """

    method: str
    matrix_set: str
    rhs_class: str
    facts: tuple[FactColumn, ...]
    reference_facts: tuple[FactColumn, ...] = ()
    counts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class GroupIdentity:
    """What every table of one report group states about itself and its methods.

    Attributes:
        label: The group: its matrix set and right-hand-side class, where it has one.
        facts: The facts of every method of the group, keyed by method name.
        counts: Per method, its planned and converged systems of the group (`COUNT_COLUMNS`).
    """

    label: GroupLabel
    facts: MethodFactTable
    counts: pl.DataFrame


def method_fact_columns(
    methods: Mapping[PreconditionerName, ConfiguredMethodPresentation],
) -> MethodFactTable:
    """The facts of ``methods`` keyed by the observation view's method column."""
    return method_fact_table(methods, OBSERVATION_METHOD_COLUMN, pl.String)


def group_identity(
    label: GroupLabel,
    methods: Mapping[PreconditionerName, ConfiguredMethodPresentation],
    observations: pl.DataFrame,
) -> GroupIdentity:
    """The identity of the group ``label`` whose systems ``observations`` are.

    Args:
        label: The group.
        methods: Every method of the group as configured.
        observations: The group's rows of the observation view.
    """
    counts = observations.group_by(OBSERVATION_METHOD_COLUMN, maintain_order=True).agg(
        pl.len().cast(pl.Int64).alias(N_PLANNED_SYSTEMS_COLUMN),
        (pl.col("outcome") == Outcome.CONVERGED.value)
        .sum()
        .cast(pl.Int64)
        .alias(N_CONVERGED_SYSTEMS_COLUMN),
    )
    return GroupIdentity(label, method_fact_columns(methods), counts)


def _scope_columns(label: GroupLabel) -> list[pl.Expr]:
    match label:
        case MatrixSetRhsTypeLabel(dataset=dataset, recipe=recipe):
            matrix_set: str | None = str(dataset)
            rhs_class: str | None = str(recipe_key(recipe))
        case MatrixSetLabel(dataset=dataset):
            matrix_set = str(dataset)
            rhs_class = None
        case AllMatrixSetsLabel():
            matrix_set = None
            rhs_class = None
        case unreachable:
            assert_never(unreachable)
    return [
        pl.lit(matrix_set, dtype=pl.String).alias(MATRIX_SET_COLUMN),
        pl.lit(rhs_class, dtype=pl.String).alias(RHS_CLASS_COLUMN),
    ]


def with_method_facts(table: pl.DataFrame, facts: MethodFactTable) -> pl.DataFrame:
    """``table`` with the fact columns of the method each row names in ``facts.key``, appended."""
    return table.join(facts.frame, on=facts.key, how="left", maintain_order="left")


def with_group_identity(
    table: pl.DataFrame, keys: MethodKeys, identity: GroupIdentity, *, counts: bool
) -> tuple[pl.DataFrame, TableColumns]:
    """``table`` with the identity columns appended, and which columns they are.

    Args:
        table: A group figure's table.
        keys: Which of its columns name methods.
        identity: The identity of the figure's group.
        counts: Whether a row is an aggregate over the group's systems that does not already
            state the method's planned and converged counts.
    """
    own = identity.facts.prefixed(keys.method, "")
    identified = with_method_facts(table.with_columns(_scope_columns(identity.label)), own)
    match keys:
        case OneMethod():
            reference_facts: tuple[FactColumn, ...] = ()
        case MethodPair(reference=reference):
            compared = identity.facts.prefixed(reference, REFERENCE_PREFIX)
            identified = with_method_facts(identified, compared)
            reference_facts = compared.columns
        case unreachable:
            assert_never(unreachable)
    if counts:
        identified = identified.join(
            identity.counts.rename({OBSERVATION_METHOD_COLUMN: keys.method}),
            on=keys.method,
            how="left",
            maintain_order="left",
        )
    return identified, TableColumns(
        method=keys.method,
        matrix_set=MATRIX_SET_COLUMN,
        rhs_class=RHS_CLASS_COLUMN,
        facts=own.columns,
        reference_facts=reference_facts,
        counts=COUNT_COLUMNS if counts else (),
    )
