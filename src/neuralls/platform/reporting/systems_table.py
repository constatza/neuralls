"""A report's ``systems.parquet``: every planned system of every method, marked held out or not.

The report writes it and an analysis over several reports reads it back, so both sides of the
format live here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import polars as pl

from neuralls.domain.solver.reporting.systems import SYSTEMS_SCHEMA
from neuralls.platform.reporting.benchmark_events import BenchmarkSchemaMismatchError

SYSTEMS_FILE: Final = "systems.parquet"
"""The systems view of a report, at its root."""


def write_systems_table(path: Path, systems: pl.DataFrame) -> None:
    """Write ``systems`` as parquet at ``path``.

    Raises:
        BenchmarkSchemaMismatchError: ``systems`` is not a systems view.
    """
    _require_schema(path, systems)
    path.parent.mkdir(parents=True, exist_ok=True)
    systems.write_parquet(path)


def read_systems_table(path: Path) -> pl.DataFrame:
    """The systems view stored at ``path``.

    Raises:
        BenchmarkSchemaMismatchError: Another neuralls version wrote the file.
    """
    systems = pl.read_parquet(path)
    _require_schema(path, systems)
    return systems


def _require_schema(path: Path, systems: pl.DataFrame) -> None:
    if systems.schema != pl.Schema(SYSTEMS_SCHEMA):
        raise BenchmarkSchemaMismatchError(path, systems.schema)
