"""A method's identifying facts as typed table columns.

A stored table names a method by an id that a reader must never parse, so every table a
consumer reads carries the facts of the method's label (`method_parts`) as columns. They are
the facts `method_identity` is made of, so two methods of one report, whose labels differ,
differ in at least one column.

A column is named by the catalog's plain symbol of its fact, so CG iterations and Jacobi
sweeps both lie in ``k``. The method's own facts take the bare symbol; the facts of the
strategy that generated its fit data take the ``fit_`` prefix, and those of each further
strategy of a mixture ``fit_<strategy>_``. A method that has no such fact holds a null there.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

import polars as pl

from neuralls.domain.presentation.methods import ConfiguredMethodPresentation, method_parts
from neuralls.shared.scientific_description.catalog import FACT_DEFINITIONS, fact_definition
from neuralls.shared.scientific_description.models import (
    DecimalFact,
    DisplayTextFact,
    FactValueKind,
    IntegerFact,
    ScientificDescription,
    ScientificFact,
    TextFact,
)
from neuralls.shared.types import PreconditionerName

FAMILY_COLUMN: Final = "family"
"""The method's name as its label writes it: ``POD-CG``, ``POD-SA``, ``Jacobi``."""

FIT_DATA_COLUMN: Final = "fit_data"
"""The name of what generated the method's fit data: a strategy, or ``Mixture``. Null for a
method that fits nothing and for one whose name already says its snapshot source."""

FIT_PREFIX: Final = "fit_"
"""Prefix of the columns holding the facts of the fit data, apart from the method's own."""

_NUMERIC_KINDS: Final = frozenset({FactValueKind.INTEGER, FactValueKind.DECIMAL})


class FactColumnType(StrEnum):
    """What a fact column holds; the value an index states for it."""

    INTEGER = "integer"
    DECIMAL = "decimal"
    TEXT = "text"


FACT_COLUMN_DTYPES: Final[Mapping[FactColumnType, type[pl.DataType]]] = {
    FactColumnType.INTEGER: pl.Int64,
    FactColumnType.DECIMAL: pl.Float64,
    FactColumnType.TEXT: pl.String,
}
"""The stored dtype of each column type."""


@dataclass(frozen=True, slots=True)
class FactColumn:
    """One fact column: its name in every table and what it holds."""

    name: str
    type: FactColumnType


class RepeatedFactColumnError(ValueError):
    """Two facts of one method fall into the same column.

    Attributes:
        column: The column both would fill.
    """

    def __init__(self, column: str) -> None:
        self.column = column
        super().__init__(f"two facts of one method share the column {column!r}")


def _symbol_types() -> dict[str, FactColumnType]:
    """The column type of every plain symbol, over all the keys that share it.

    The type follows from the catalog alone, so a column has one dtype in every report. Keys
    sharing a symbol may differ in kind: a sweep count and a threshold are both ``η``, which
    makes a decimal column, where a count is still exact; a damping is a number or a named
    rule, which makes a text column holding the number as written.
    """
    kinds: dict[str, set[FactValueKind]] = {}
    for definition in FACT_DEFINITIONS:
        kinds.setdefault(definition.plain_symbol, set()).update(definition.value_kinds)
    types: dict[str, FactColumnType] = {}
    for symbol, of_symbol in kinds.items():
        if of_symbol <= {FactValueKind.INTEGER}:
            types[symbol] = FactColumnType.INTEGER
        elif of_symbol <= _NUMERIC_KINDS:
            types[symbol] = FactColumnType.DECIMAL
        else:
            types[symbol] = FactColumnType.TEXT
    return types


_SYMBOL_TYPES: Final = _symbol_types()

type FactCell = int | float | str


def _cell(fact: ScientificFact, column: FactColumnType) -> FactCell:
    match fact:
        case IntegerFact(value=number) | DecimalFact(value=number):
            match column:
                case FactColumnType.INTEGER:
                    return number
                case FactColumnType.DECIMAL:
                    return float(number)
                case FactColumnType.TEXT:
                    return repr(number)
                case _:
                    assert_never(column)
        case TextFact(value=value):
            return value
        case DisplayTextFact(value=label):
            return label.text
        case _:
            assert_never(fact)


def _part_cells(part: ScientificDescription, prefix: str) -> dict[FactColumn, FactCell]:
    cells: dict[FactColumn, FactCell] = {}
    for fact in (*part.facts, *part.context_facts):
        symbol = fact_definition(fact.key).plain_symbol
        column = FactColumn(f"{prefix}{symbol}", _SYMBOL_TYPES[symbol])
        if column in cells:
            raise RepeatedFactColumnError(column.name)
        cells[column] = _cell(fact, column.type)
    return cells


def _strategy_prefix(strategy: ScientificDescription) -> str:
    return f"{FIT_PREFIX}{re.sub(r'[^a-z0-9]+', '_', strategy.base_name.lower())}_"


def method_facts(configured: ConfiguredMethodPresentation) -> dict[FactColumn, FactCell]:
    """The fact columns ``configured`` fills, with its values, in label order.

    Raises:
        RepeatedFactColumnError: Two of its facts fall into one column.
    """
    method, *fit_data = method_parts(configured)
    cells: dict[FactColumn, FactCell] = {
        FactColumn(FAMILY_COLUMN, FactColumnType.TEXT): method.base_name,
        **_part_cells(method, ""),
    }
    for position, part in enumerate(fit_data):
        if position == 0:
            cells[FactColumn(FIT_DATA_COLUMN, FactColumnType.TEXT)] = part.base_name
        own = _part_cells(part, FIT_PREFIX if position == 0 else _strategy_prefix(part))
        repeated = cells.keys() & own.keys()
        if repeated:
            raise RepeatedFactColumnError(min(column.name for column in repeated))
        cells |= own
    return cells


@dataclass(frozen=True, slots=True, eq=False)
class MethodFactTable:
    """The facts of several methods, one row each.

    Attributes:
        key: The name of the column that holds the method's key.
        columns: The fact columns, ``family`` first, then by first appearance.
        frame: ``key``, then ``columns``; a fact a method does not have is null.
    """

    key: str
    columns: tuple[FactColumn, ...]
    frame: pl.DataFrame

    def prefixed(self, key: str, prefix: str) -> MethodFactTable:
        """The same facts keyed by ``key``, every fact column named with ``prefix``.

        For the second method of a row that compares two.
        """
        columns = tuple(
            FactColumn(f"{prefix}{column.name}", column.type) for column in self.columns
        )
        renamed = self.frame.rename(
            {self.key: key, **{old.name: new.name for old, new in zip(self.columns, columns)}}
        )
        return MethodFactTable(key, columns, renamed)


def method_fact_table[K: (int, PreconditionerName)](
    methods: Mapping[K, ConfiguredMethodPresentation], key: str, key_dtype: type[pl.DataType]
) -> MethodFactTable:
    """The facts of ``methods`` as one table keyed by the column ``key`` of ``key_dtype``.

    Raises:
        RepeatedFactColumnError: Two facts of one method fall into one column.
    """
    rows = {method: method_facts(configured) for method, configured in methods.items()}
    columns = tuple(dict.fromkeys(column for cells in rows.values() for column in cells))
    frame = pl.DataFrame(
        {
            key: pl.Series(list(rows), dtype=key_dtype),
            **{
                column.name: pl.Series(
                    [cells.get(column) for cells in rows.values()],
                    dtype=FACT_COLUMN_DTYPES[column.type],
                )
                for column in columns
            },
        }
    )
    return MethodFactTable(key, columns, frame)
