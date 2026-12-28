"""The tables of a scaling analysis: the series, their slopes and the offline break-evens.

They lie at the root of the analysis's directory, where its figures are drawn from the series
table, and a paper reads them as they are.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl

from neuralls.domain.benchmarking.scaling import BREAKEVEN_SCHEMA, SERIES_SCHEMA, SLOPES_SCHEMA
from neuralls.domain.presentation.fact_columns import MethodFactTable, method_fact_table
from neuralls.domain.presentation.methods import ConfiguredMethodPresentation
from neuralls.platform.reporting.figure_table import InvalidFigureTableError, write_group_table
from neuralls.platform.reporting.table_identity import REFERENCE_PREFIX, with_method_facts

SERIES_FILE: Final = "series.parquet"
"""Each method's summary of every metric at every size it completed."""

SLOPES_FILE: Final = "slopes.parquet"
"""The log-log slope of every series and metric against the size."""

BREAKEVEN_FILE: Final = "breakeven.parquet"
"""The offline break-even of every method pair at every size."""

SCALING_TABLE_FILES: Final = (SERIES_FILE, SLOPES_FILE, BREAKEVEN_FILE)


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


SERIES_COLUMN: Final = "series"
REFERENCE_SERIES_COLUMN: Final = "reference_series"


def series_fact_columns(
    series: Mapping[int, ConfiguredMethodPresentation],
) -> MethodFactTable:
    """The facts of each series' method, keyed by the series number."""
    return method_fact_table(series, SERIES_COLUMN, pl.Int64)


def write_scaling_tables(directory: Path, tables: ScalingTables, facts: MethodFactTable) -> None:
    """Write ``tables`` as parquet into ``directory``, which exists.

    Each is stored with the fact columns of its series' method after its own, as a report's
    tables are, and the break-evens also with those of the series compared against.

    Args:
        directory: Where the tables go.
        tables: The tables.
        facts: `series_fact_columns` of every series of ``tables``.

    Raises:
        InvalidFigureTableError: A table does not have its schema.
    """
    compared = facts.prefixed(REFERENCE_SERIES_COLUMN, REFERENCE_PREFIX)
    stored: Mapping[str, tuple[pl.DataFrame, Mapping[str, pl.DataType | type[pl.DataType]]]] = {
        SERIES_FILE: (tables.series, SERIES_SCHEMA),
        SLOPES_FILE: (tables.slopes, SLOPES_SCHEMA),
        BREAKEVEN_FILE: (tables.breakeven, BREAKEVEN_SCHEMA),
    }
    for name, (table, schema) in stored.items():
        if table.schema != pl.Schema(schema):
            raise InvalidFigureTableError(f"the table does not have the schema of {name}")
        stored_table = with_method_facts(table, facts)
        if name == BREAKEVEN_FILE:
            stored_table = with_method_facts(stored_table, compared)
        write_group_table(directory / name, stored_table)
