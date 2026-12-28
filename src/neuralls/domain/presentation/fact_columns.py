"""A method's identifying facts as typed table columns.

A stored table names a method by an id that a reader must never parse, so every table a
consumer reads carries the facts of the method's label (`method_parts`) as columns. They are
the facts `method_identity` is made of, so two methods whose labels differ, differ in at least
one column; `method_fact_table` refuses two that do not.

A column is named by the catalog key of its fact (``coarse_dimension``, ``threshold``), never by
its symbol: several keys share a symbol (CG iterations and Jacobi sweeps are both ``k``) and a
symbol is notation, which a reader takes from the figure index beside the column's type. The
column's dtype follows from the kinds the catalog allows the key. A key that takes a number or
a named rule (a damping that is ``0.6`` or ``auto``) has two columns, ``<key>`` for the number
and ``<key>_rule`` for the rule, exactly one of them set where the method has the fact.

The method's own facts take the bare key. The facts of what generated its fit data take the
``fit_data_`` prefix, also where the label writes them inside the method's own parenthesis
(POD-CG), so a strategy's fact lies in one column whatever the label looks like; those of each
further strategy of a mixture take ``fit_data__<strategy>__``, which no key can begin with
after ``fit_data_`` since a key starts with a letter. A method that has no such fact holds a
null there.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, assert_never

import polars as pl

from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    DatasetQualifiedMethodPresentation,
    StandaloneMethodPresentation,
    method_parts,
)
from neuralls.domain.presentation.qualifier import dataset_qualifier
from neuralls.shared.scientific_description.catalog import (
    FACT_DEFINITIONS,
    FactDefinition,
    FactValueKindError,
    fact_definition,
)
from neuralls.shared.scientific_description.models import (
    DecimalFact,
    DisplayTextFact,
    FactValueKind,
    FieldKey,
    IntegerFact,
    ScientificDescription,
    ScientificFact,
    TextFact,
)
from neuralls.shared.types import PreconditionerName

MATRIX_SET_COLUMN: Final = "matrix_set"
"""The matrix set a stored table's row lies in; null where its group pools several."""

RHS_CLASS_COLUMN: Final = "rhs_class"
"""The recipe key of a row's right-hand-side class; null where its group pools several."""

FAMILY_COLUMN: Final = "family"
"""The method's name as its label writes it: ``POD-CG``, ``POD-SA``, ``Jacobi``."""

FIT_DATA_COLUMN: Final = "fit_data"
"""The name of what generated the method's fit data: a strategy, or ``Mixture``. Null for a
method that fits nothing."""

FIT_PREFIX: Final = "fit_data_"
"""Prefix of the columns holding the facts of the fit data, apart from the method's own."""

RULE_SUFFIX: Final = "_rule"
"""Suffix of the column holding the named rule of a fact that is a number or a rule."""

_NUMBER_KINDS: Final = frozenset({FactValueKind.INTEGER, FactValueKind.DECIMAL})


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

_KIND_TYPES: Final[Mapping[FactValueKind, FactColumnType]] = {
    FactValueKind.INTEGER: FactColumnType.INTEGER,
    FactValueKind.DECIMAL: FactColumnType.DECIMAL,
    FactValueKind.TEXT: FactColumnType.TEXT,
    FactValueKind.LABEL: FactColumnType.TEXT,
}
"""The column type of a key that takes values of one kind."""


@dataclass(frozen=True, slots=True)
class NameColumn:
    """A text column holding a name of the method's label: its family or its fit data."""

    name: str


@dataclass(frozen=True, slots=True)
class FactColumn:
    """One fact column: its name in every table, what it holds and which fact it states.

    Attributes:
        name: The column, the fact's key behind the prefix of what the fact describes.
        type: What it holds.
        fact: The catalog key of the fact.
        symbol: The catalog's plain symbol of the fact, for a reader that labels an axis.
    """

    name: str
    type: FactColumnType
    fact: FieldKey
    symbol: str


type MethodColumn = NameColumn | FactColumn
"""A column that identifies a method."""


def column_type(column: MethodColumn) -> FactColumnType:
    """What ``column`` holds."""
    match column:
        case NameColumn():
            return FactColumnType.TEXT
        case FactColumn(type=held):
            return held
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class OneColumn:
    """A key whose values are of one kind: one column."""

    column: FactColumn


@dataclass(frozen=True, slots=True)
class NumberOrRule:
    """A key that takes a number or a named rule: one column each, one set per method."""

    number: FactColumn
    rule: FactColumn


type FactLayout = OneColumn | NumberOrRule
"""The columns of one catalog key."""


class UnstorableFactKindsError(ValueError):
    """The kinds the catalog allows a key are neither one kind nor a number or a rule.

    Attributes:
        key: The key.
        kinds: The kinds it takes.
    """

    def __init__(self, key: FieldKey, kinds: frozenset[FactValueKind]) -> None:
        self.key = key
        self.kinds = kinds
        names = ", ".join(sorted(kind.value for kind in kinds))
        super().__init__(f"fact {key.value!r} takes {names} values, which no column layout holds")


class RepeatedFactColumnError(ValueError):
    """Two facts fall into the same column.

    Attributes:
        column: The column both would fill.
    """

    def __init__(self, column: str) -> None:
        self.column = column
        super().__init__(
            f"two facts share the column {column!r}. For a method, its fit dataset mixes two "
            "strategies of one name, whose facts lie in the same columns: give it a dataset "
            "whose strategies differ in name. For the catalog, a key has the name of another "
            "key's rule column."
        )


class IndistinctMethodFactsError(ValueError):
    """Two methods a table must tell apart have the same value in every fact column.

    Attributes:
        methods: The two, by the key the table names them with.
    """

    def __init__(self, methods: tuple[int | PreconditionerName, int | PreconditionerName]) -> None:
        self.methods = methods
        first, other = methods
        super().__init__(
            f"the methods {first!r} and {other!r} have the same facts, so no column of a "
            "stored table tells their rows apart. A stored result states a method's facts "
            "and not the dataset it was fitted on, so two methods that differ only in their "
            "fit dataset are one method to a reader of the tables: keep one of them in the "
            "case, or give them different facts."
        )


def fact_layout(definition: FactDefinition) -> FactLayout:
    """The unprefixed columns of ``definition``'s key, from the kinds the catalog allows it.

    Raises:
        UnstorableFactKindsError: The kinds are neither one kind nor a number or a rule.
    """
    key = definition.key
    kinds = definition.value_kinds
    numbers = kinds & _NUMBER_KINDS
    if len(kinds) == 1:
        (kind,) = kinds
        return OneColumn(FactColumn(key.value, _KIND_TYPES[kind], key, definition.plain_symbol))
    if len(numbers) == 1 and kinds == numbers | {FactValueKind.TEXT}:
        (number,) = numbers
        return NumberOrRule(
            number=FactColumn(key.value, _KIND_TYPES[number], key, definition.plain_symbol),
            rule=FactColumn(
                f"{key.value}{RULE_SUFFIX}", FactColumnType.TEXT, key, definition.plain_symbol
            ),
        )
    raise UnstorableFactKindsError(key, kinds)


def _layout_columns(layout: FactLayout) -> tuple[FactColumn, ...]:
    match layout:
        case OneColumn(column=column):
            return (column,)
        case NumberOrRule(number=number, rule=rule):
            return (number, rule)
        case unreachable:
            assert_never(unreachable)


def catalog_fact_columns(definitions: Sequence[FactDefinition]) -> tuple[FactColumn, ...]:
    """The unprefixed column of every key of ``definitions``, each name once.

    Raises:
        UnstorableFactKindsError: A key's kinds have no column layout.
        RepeatedFactColumnError: A rule column has the name of another key's column.
    """
    columns: dict[str, FactColumn] = {}
    for definition in definitions:
        for column in _layout_columns(fact_layout(definition)):
            if column.name in columns:
                raise RepeatedFactColumnError(column.name)
            columns[column.name] = column
    return tuple(columns.values())


CATALOG_FACT_COLUMNS: Final = catalog_fact_columns(FACT_DEFINITIONS)
"""Every column a method's own fact can lie in; checked once, when the module is imported, so
a new catalog key that no column can hold fails before any table is written."""

type FactCell = int | float | str | None
"""A fact column's value for one method; null where the method does not have the fact, and in
the column of a number-or-rule pair the method's value does not fill."""


def _value(fact: ScientificFact) -> int | float | str:
    match fact:
        case IntegerFact(value=number) | DecimalFact(value=number):
            return number
        case TextFact(value=value):
            return value
        case DisplayTextFact(value=label):
            return label.text
        case unreachable:
            assert_never(unreachable)


def _fact_cells(fact: ScientificFact, prefix: str) -> dict[MethodColumn, FactCell]:
    definition = fact_definition(fact.key)
    match fact_layout(definition):
        case OneColumn(column=column):
            return {replace(column, name=f"{prefix}{column.name}"): _value(fact)}
        case NumberOrRule(number=number, rule=rule):
            number_column = replace(number, name=f"{prefix}{number.name}")
            rule_column = replace(rule, name=f"{prefix}{rule.name}")
            match fact:
                case IntegerFact(value=value) | DecimalFact(value=value):
                    return {number_column: value, rule_column: None}
                case TextFact(value=named):
                    return {number_column: None, rule_column: named}
                case DisplayTextFact():
                    raise FactValueKindError(fact.key, FactValueKind.LABEL, definition.value_kinds)
                case unreachable:
                    assert_never(unreachable)
        case unreachable:
            assert_never(unreachable)


def _facts(part: ScientificDescription) -> tuple[ScientificFact, ...]:
    return (*part.facts, *part.context_facts)


def _add(cells: dict[MethodColumn, FactCell], more: Mapping[MethodColumn, FactCell]) -> None:
    for column, cell in more.items():
        if column in cells:
            raise RepeatedFactColumnError(column.name)
        cells[column] = cell


def _strategy_prefix(strategy: ScientificDescription) -> str:
    return f"{FIT_PREFIX}_{re.sub(r'[^a-z0-9]+', '_', strategy.base_name.lower())}__"


def method_facts(configured: ConfiguredMethodPresentation) -> dict[MethodColumn, FactCell]:
    """The columns ``configured`` fills, with its values: its own, then those of its fit data.

    Raises:
        RepeatedFactColumnError: Two of its facts fall into one column.
    """
    method, *further = method_parts(configured)
    cells: dict[MethodColumn, FactCell] = {NameColumn(FAMILY_COLUMN): method.base_name}
    match configured:
        case StandaloneMethodPresentation():
            for fact in _facts(method):
                _add(cells, _fact_cells(fact, ""))
        case DatasetQualifiedMethodPresentation(method=declared, dataset=dataset):
            # A label may write the strategy's facts inside the method's parenthesis; they
            # are told from the method's own by the keys the method declared itself.
            own = {fact.key for fact in _facts(declared)}
            for fact in _facts(method):
                if fact.key in own:
                    _add(cells, _fact_cells(fact, ""))
            cells[NameColumn(FIT_DATA_COLUMN)] = dataset_qualifier(dataset)[0].base_name
            for fact in _facts(method):
                if fact.key not in own:
                    _add(cells, _fact_cells(fact, FIT_PREFIX))
            for position, part in enumerate(further):
                prefix = FIT_PREFIX if position == 0 else _strategy_prefix(part)
                for fact in _facts(part):
                    _add(cells, _fact_cells(fact, prefix))
        case unreachable:
            assert_never(unreachable)
    return cells


@dataclass(frozen=True, slots=True, eq=False)
class MethodFactTable:
    """The facts of several methods, one row each.

    Attributes:
        key: The name of the column that holds the method's key.
        columns: The identifying columns, ``family`` first, then by first appearance.
        frame: ``key``, then ``columns``; a fact a method does not have is null.
    """

    key: str
    columns: tuple[MethodColumn, ...]
    frame: pl.DataFrame

    def prefixed(self, key: str, prefix: str) -> MethodFactTable:
        """The same facts keyed by ``key``, every identifying column named with ``prefix``.

        For the second method of a row that compares two.
        """
        columns = tuple(replace(column, name=f"{prefix}{column.name}") for column in self.columns)
        renamed = self.frame.rename(
            {self.key: key, **{old.name: new.name for old, new in zip(self.columns, columns)}}
        )
        return MethodFactTable(key, columns, renamed)


def _stated(cells: Mapping[MethodColumn, FactCell]) -> frozenset[tuple[str, int | float | str]]:
    """The columns ``cells`` sets, with their values: what a table's row shows of the method."""
    return frozenset((column.name, cell) for column, cell in cells.items() if cell is not None)


def method_fact_table[K: (int, PreconditionerName)](
    cohorts: Sequence[Mapping[K, ConfiguredMethodPresentation]],
    key: str,
    key_dtype: type[pl.DataType],
) -> MethodFactTable:
    """The facts of every method of ``cohorts`` as one table keyed by the column ``key``.

    Args:
        cohorts: The methods, by the key their rows name them with, in the sets whose rows a
            reader must tell apart by the fact columns alone: the methods of one report, the
            series of one right-hand-side class. A key lies in one cohort only.
        key: The name of the key column.
        key_dtype: Its dtype.

    Raises:
        RepeatedFactColumnError: Two facts of one method fall into one column.
        IndistinctMethodFactsError: Two methods of one cohort have the same facts.
    """
    rows: dict[K, dict[MethodColumn, FactCell]] = {}
    for cohort in cohorts:
        seen: dict[frozenset[tuple[str, int | float | str]], K] = {}
        for method, configured in cohort.items():
            cells = method_facts(configured)
            other = seen.setdefault(_stated(cells), method)
            if other != method:
                raise IndistinctMethodFactsError((other, method))
            rows[method] = cells
    columns = tuple(dict.fromkeys(column for cells in rows.values() for column in cells))
    frame = pl.DataFrame(
        {
            key: pl.Series(list(rows), dtype=key_dtype),
            **{
                column.name: pl.Series(
                    [cells.get(column) for cells in rows.values()],
                    dtype=FACT_COLUMN_DTYPES[column_type(column)],
                )
                for column in columns
            },
        }
    )
    return MethodFactTable(key, columns, frame)
