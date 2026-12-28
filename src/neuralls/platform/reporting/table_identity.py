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
    MATRIX_SET_COLUMN,
    RHS_CLASS_COLUMN,
    MethodColumn,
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
"""The observation view states the matrix set and the class of every system itself, under the
names its computations use; a stored table states them as `MATRIX_SET_COLUMN` and
`RHS_CLASS_COLUMN`."""


class FactColumnClashError(ValueError):
    """A table already has a column with the name of a fact column it would gain.

    A join would rename the second silently, and a reader would then take the table's own
    column for the method's fact.

    Attributes:
        columns: The names both have, sorted.
    """

    def __init__(self, columns: tuple[str, ...]) -> None:
        self.columns = columns
        super().__init__(
            f"the table's own columns {list(columns)} have the names of fact columns of its "
            "methods. No case change resolves this: a fact key and a table column of neuralls "
            "share a name, and one of the two has to be renamed in the code."
        )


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
class OneMatrixSet:
    """A table whose every row lies in one matrix set and one right-hand-side class.

    Attributes:
        matrix_set: The column holding the matrix set.
        rhs_class: The column holding the recipe key of the right-hand-side class.
    """

    matrix_set: str
    rhs_class: str


@dataclass(frozen=True, slots=True)
class AcrossMatrixSets:
    """A table whose rows each span several matrix sets, on one right-hand-side class.

    Attributes:
        rhs_class: The column holding the recipe key of the right-hand-side class.
    """

    rhs_class: str


type ScopeColumns = OneMatrixSet | AcrossMatrixSets
"""Which columns of a stored table say what its rows' systems are."""

STORED_SCOPE: Final = OneMatrixSet(MATRIX_SET_COLUMN, RHS_CLASS_COLUMN)
"""The scope columns of a table whose rows each lie in one matrix set."""


@dataclass(frozen=True, slots=True)
class TableColumns:
    """Which columns of a stored table hold its identity.

    Attributes:
        method: The column holding the method's key, which only joins tables of one report.
        scope: The columns holding the matrix set and the right-hand-side class.
        facts: The identifying columns of ``method``.
        reference_facts: Those of the method compared against; empty when a row stands for
            one method.
        counts: The planned and converged system counts of the row's method in the group;
            empty when a row is no aggregate over the group's systems, states its own planned
            count, or compares two methods.
    """

    method: str
    scope: ScopeColumns
    facts: tuple[MethodColumn, ...]
    reference_facts: tuple[MethodColumn, ...] = ()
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
    """The facts of a report's ``methods`` keyed by the observation view's method column.

    Raises:
        IndistinctMethodFactsError: Two of the methods have the same facts.
    """
    return method_fact_table([methods], OBSERVATION_METHOD_COLUMN, pl.String)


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
    """``table`` with the fact columns of the method each row names in ``facts.key``, appended.

    Raises:
        FactColumnClashError: ``table`` has a column with the name of one of the fact columns.
    """
    clashing = set(table.columns) & {column.name for column in facts.columns}
    if clashing:
        raise FactColumnClashError(tuple(sorted(clashing)))
    return table.join(facts.frame, on=facts.key, how="left", maintain_order="left")


def with_group_identity(
    table: pl.DataFrame, keys: MethodKeys, identity: GroupIdentity, *, counts: bool
) -> tuple[pl.DataFrame, TableColumns]:
    """``table`` with the identity columns appended, and which columns they are.

    Args:
        table: A group figure's table.
        keys: Which of its columns name methods.
        identity: The identity of the figure's group.
        counts: Whether a row gains its method's planned and converged counts of the group.

    Raises:
        FactColumnClashError: ``table`` has a column with the name of an identity column.
    """
    own = identity.facts.prefixed(keys.method, "")
    identified = with_method_facts(table.with_columns(_scope_columns(identity.label)), own)
    match keys:
        case OneMethod():
            reference_facts: tuple[MethodColumn, ...] = ()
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
        scope=STORED_SCOPE,
        facts=own.columns,
        reference_facts=reference_facts,
        counts=COUNT_COLUMNS if counts else (),
    )
