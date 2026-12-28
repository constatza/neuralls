"""The tables of a scaling analysis: the series, their slopes and the offline break-evens.

They lie at the root of the analysis's directory, where its figures are drawn from the series
table, and a paper reads them as they are: each states its right-hand-side class, its series'
facts and, where a row lies at one point, that point's matrix set and experiment, under the
names a report's tables use, and the analysis's index lists them as a report's lists its own.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, assert_never

import polars as pl

from neuralls.domain.benchmarking.scaling import (
    BREAKEVEN_SCHEMA,
    POINT_COLUMN,
    REFERENCE_SERIES_COLUMN,
    SERIES_COLUMN,
    SERIES_SCHEMA,
    SLOPES_SCHEMA,
)
from neuralls.domain.presentation.fact_columns import (
    RHS_CLASS_COLUMN,
    MethodFactTable,
    method_fact_table,
)
from neuralls.domain.presentation.methods import ConfiguredMethodPresentation
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.figure_table import InvalidFigureTableError, write_group_table
from neuralls.platform.reporting.table_identity import (
    REFERENCE_PREFIX,
    STORED_SCOPE,
    AcrossMatrixSets,
    MethodKeys,
    MethodPair,
    OneMethod,
    ScopeColumns,
    TableColumns,
    with_method_facts,
)
from neuralls.platform.reporting.table_index import RootTableKind, TableIndexEntry

SERIES_FILE: Final = "series.parquet"
"""Each method's summary of every metric at every size it completed."""

SLOPES_FILE: Final = "slopes.parquet"
"""The log-log slope of every series and metric against the size."""

BREAKEVEN_FILE: Final = "breakeven.parquet"
"""The offline break-even of every method pair at every size."""

SCALING_TABLE_FILES: Final = (SERIES_FILE, SLOPES_FILE, BREAKEVEN_FILE)

EXPERIMENT_COLUMN: Final = "experiment"
"""The experiment of a row's point, ``<case>/<config>``: the report the row was computed from."""


@dataclass(frozen=True, slots=True, eq=False)
class ScalingTables:
    """The three tables of one scaling analysis.

    Attributes:
        series: ``SERIES_SCHEMA``.
        slopes: ``SLOPES_SCHEMA``.
        breakeven: ``BREAKEVEN_SCHEMA``.
    """

    series: pl.DataFrame
    slopes: pl.DataFrame
    breakeven: pl.DataFrame


@dataclass(frozen=True, slots=True)
class _StoredTable:
    """How one of the tables is stored: its schema, its kind and its identity columns."""

    kind: RootTableKind
    schema: Mapping[str, pl.DataType | type[pl.DataType]]
    keys: MethodKeys
    scope: ScopeColumns


_SERIES_KEY: Final = OneMethod(SERIES_COLUMN)

_STORED: Final[Mapping[str, _StoredTable]] = {
    SERIES_FILE: _StoredTable(
        RootTableKind.SCALING_SERIES, SERIES_SCHEMA, _SERIES_KEY, STORED_SCOPE
    ),
    SLOPES_FILE: _StoredTable(
        RootTableKind.SCALING_SLOPES,
        SLOPES_SCHEMA,
        _SERIES_KEY,
        AcrossMatrixSets(RHS_CLASS_COLUMN),
    ),
    BREAKEVEN_FILE: _StoredTable(
        RootTableKind.SCALING_BREAKEVEN,
        BREAKEVEN_SCHEMA,
        MethodPair(SERIES_COLUMN, REFERENCE_SERIES_COLUMN),
        STORED_SCOPE,
    ),
}


def series_fact_columns(
    classes: Sequence[Mapping[int, ConfiguredMethodPresentation]],
) -> MethodFactTable:
    """The facts of each series' method, keyed by the series number.

    Args:
        classes: The series of each right-hand-side class. The same method is one series in
            each class, so only the series of one class must differ in their facts.

    Raises:
        IndistinctMethodFactsError: Two series of one class have the same facts.
    """
    return method_fact_table(classes, SERIES_COLUMN, pl.Int64)


def _with_experiment(table: pl.DataFrame, experiments: Sequence[CaseConfigKey]) -> pl.DataFrame:
    """``table`` with the experiment of each row's point, where a row lies at one point."""
    if POINT_COLUMN not in table.columns:
        return table
    points = pl.DataFrame(
        {
            POINT_COLUMN: pl.Series(range(len(experiments)), dtype=pl.Int64),
            EXPERIMENT_COLUMN: pl.Series(
                [str(experiment) for experiment in experiments], dtype=pl.String
            ),
        }
    )
    return table.join(points, on=POINT_COLUMN, how="left", maintain_order="left")


def write_scaling_tables(
    directory: Path,
    tables: ScalingTables,
    facts: MethodFactTable,
    experiments: Sequence[CaseConfigKey],
) -> tuple[TableIndexEntry, ...]:
    """Write ``tables`` as parquet into ``directory``, which exists; return their index entries.

    Each is stored with its point's experiment, where its rows lie at one point, and the fact
    columns of its series' method after its own, as a report's tables are, and the
    break-evens also with those of the series compared against.

    Args:
        directory: Where the tables go.
        tables: The tables.
        facts: `series_fact_columns` of every series of ``tables``.
        experiments: The experiment of each point, in the analysis's order.

    Raises:
        InvalidFigureTableError: A table does not have its schema.
        FactColumnClashError: A table's own column has the name of a fact column.
    """
    frames = {
        SERIES_FILE: tables.series,
        SLOPES_FILE: tables.slopes,
        BREAKEVEN_FILE: tables.breakeven,
    }
    entries: list[TableIndexEntry] = []
    for name, stored in _STORED.items():
        table = frames[name]
        if table.schema != pl.Schema(stored.schema):
            raise InvalidFigureTableError(f"the table does not have the schema of {name}")
        identified = with_method_facts(_with_experiment(table, experiments), facts)
        match stored.keys:
            case OneMethod(method=method):
                columns = TableColumns(method=method, scope=stored.scope, facts=facts.columns)
            case MethodPair(method=method, reference=reference):
                compared = facts.prefixed(reference, REFERENCE_PREFIX)
                identified = with_method_facts(identified, compared)
                columns = TableColumns(
                    method=method,
                    scope=stored.scope,
                    facts=facts.columns,
                    reference_facts=compared.columns,
                )
            case unreachable:
                assert_never(unreachable)
        write_group_table(directory / name, identified)
        entries.append(TableIndexEntry(name, stored.kind, columns))
    return tuple(entries)
