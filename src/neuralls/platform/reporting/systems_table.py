"""A report's ``systems.parquet``: every planned system of every method, marked held out or not.

The report writes it and an analysis over several reports reads it back, so both sides of the
format live here. It is stored under the names every stored table uses, so the view's matrix
set and right-hand-side class columns are renamed on the way out and back. After the view's
columns it holds the fact columns of each row's method, which differ between reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import polars as pl

from neuralls.domain.presentation.fact_columns import (
    MATRIX_SET_COLUMN,
    RHS_CLASS_COLUMN,
    MethodFactTable,
)
from neuralls.domain.solver.reporting.systems import SYSTEMS_SCHEMA
from neuralls.platform.reporting.benchmark_events import BenchmarkSchemaMismatchError
from neuralls.platform.reporting.table_identity import (
    OBSERVATION_MATRIX_SET_COLUMN,
    OBSERVATION_RHS_CLASS_COLUMN,
    STORED_SCOPE,
    TableColumns,
    with_method_facts,
)

SYSTEMS_FILE: Final = "systems.parquet"
"""The systems view of a report, at its root."""

_STORED_NAMES: Final = {
    OBSERVATION_MATRIX_SET_COLUMN: MATRIX_SET_COLUMN,
    OBSERVATION_RHS_CLASS_COLUMN: RHS_CLASS_COLUMN,
}
"""The view's columns that a stored table states under another name."""

_VIEW_NAMES: Final = {stored: view for view, stored in _STORED_NAMES.items()}

_STORED_SCHEMA: Final = pl.DataFrame(schema=SYSTEMS_SCHEMA).rename(_STORED_NAMES).schema
"""The systems view's columns and dtypes as the file holds them, in order."""


def write_systems_table(path: Path, systems: pl.DataFrame, facts: MethodFactTable) -> TableColumns:
    """Write ``systems`` with the facts of each row's method at ``path``; return its identity columns.

    Args:
        path: The file.
        systems: The systems view.
        facts: The facts of every method of ``systems``, keyed by its method column.

    Raises:
        BenchmarkSchemaMismatchError: ``systems`` is not a systems view.
        FactColumnClashError: A column of the view has the name of a fact column.
    """
    if systems.schema != pl.Schema(SYSTEMS_SCHEMA):
        raise BenchmarkSchemaMismatchError(path, systems.schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    with_method_facts(systems.rename(_STORED_NAMES), facts).write_parquet(path)
    return TableColumns(method=facts.key, scope=STORED_SCOPE, facts=facts.columns)


def read_systems_table(path: Path) -> pl.DataFrame:
    """The systems view stored at ``path``, without the fact columns after it.

    Raises:
        BenchmarkSchemaMismatchError: Another neuralls version wrote the file.
    """
    stored = pl.read_parquet(path)
    if list(stored.schema.items())[: len(_STORED_SCHEMA)] != list(_STORED_SCHEMA.items()):
        raise BenchmarkSchemaMismatchError(path, stored.schema)
    return stored.select(list(_STORED_SCHEMA)).rename(_VIEW_NAMES)
