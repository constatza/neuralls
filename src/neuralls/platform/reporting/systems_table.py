"""A report's ``systems.parquet``: every planned system of every method, marked held out or not.

The report writes it and an analysis over several reports reads it back, so both sides of the
format live here. After the columns of the systems view it holds the fact columns of each
row's method, which differ between reports; the view itself already states each system's
matrix set and right-hand-side class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import polars as pl

from neuralls.domain.presentation.fact_columns import MethodFactTable
from neuralls.domain.solver.reporting.systems import SYSTEMS_SCHEMA
from neuralls.platform.reporting.benchmark_events import BenchmarkSchemaMismatchError
from neuralls.platform.reporting.table_identity import (
    OBSERVATION_MATRIX_SET_COLUMN,
    OBSERVATION_RHS_CLASS_COLUMN,
    TableColumns,
    with_method_facts,
)

SYSTEMS_FILE: Final = "systems.parquet"
"""The systems view of a report, at its root."""

SYSTEMS_TABLE_KIND: Final = "systems"
"""What the figure index calls the table."""


def write_systems_table(path: Path, systems: pl.DataFrame, facts: MethodFactTable) -> TableColumns:
    """Write ``systems`` with the facts of each row's method at ``path``; return its identity columns.

    Args:
        path: The file.
        systems: The systems view.
        facts: The facts of every method of ``systems``, keyed by its method column.

    Raises:
        BenchmarkSchemaMismatchError: ``systems`` is not a systems view.
    """
    if systems.schema != pl.Schema(SYSTEMS_SCHEMA):
        raise BenchmarkSchemaMismatchError(path, systems.schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    with_method_facts(systems, facts).write_parquet(path)
    return TableColumns(
        method=facts.key,
        matrix_set=OBSERVATION_MATRIX_SET_COLUMN,
        rhs_class=OBSERVATION_RHS_CLASS_COLUMN,
        facts=facts.columns,
    )


def read_systems_table(path: Path) -> pl.DataFrame:
    """The systems view stored at ``path``, without the fact columns after it.

    Raises:
        BenchmarkSchemaMismatchError: Another neuralls version wrote the file.
    """
    stored = pl.read_parquet(path)
    view = pl.Schema(SYSTEMS_SCHEMA)
    if list(stored.schema.items())[: len(view)] != list(view.items()):
        raise BenchmarkSchemaMismatchError(path, stored.schema)
    return stored.select(list(view))
