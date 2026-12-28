"""``systems.parquet``: the systems view round-trips and no other table is written or read."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from neuralls.domain.solver.models.split_record import DatasetSplitRecord, MatrixDisjoint
from neuralls.domain.solver.reporting.systems import systems_frame
from neuralls.platform.reporting.benchmark_events import BenchmarkSchemaMismatchError
from neuralls.platform.reporting.systems_table import (
    SYSTEMS_FILE,
    read_systems_table,
    write_systems_table,
)
from neuralls.shared.types import DatasetId, MatrixId


@pytest.fixture(scope="module")
def systems(report_observations: pl.DataFrame) -> pl.DataFrame:
    """The report workload with matrices 3 and 4 held out."""
    record = DatasetSplitRecord(
        dataset=DatasetId("ds"),
        split_digest="sha256:" + "b" * 64,
        train_rows=6,
        validation_rows=0,
        test_rows=3,
        fit_matrix_ids=(MatrixId(1), MatrixId(2)),
        test_matrix_ids=(MatrixId(3), MatrixId(4)),
        separation=MatrixDisjoint(),
    )
    return systems_frame(report_observations, [record])


def test_the_systems_table_reads_back_as_written(systems: pl.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "report" / SYSTEMS_FILE

    write_systems_table(path, systems)

    assert read_systems_table(path).equals(systems)


def test_a_table_without_the_systems_schema_is_neither_written_nor_read(
    systems: pl.DataFrame, report_observations: pl.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / SYSTEMS_FILE

    with pytest.raises(BenchmarkSchemaMismatchError) as unwritten:
        write_systems_table(path, report_observations)
    report_observations.write_parquet(path)
    with pytest.raises(BenchmarkSchemaMismatchError) as unread:
        read_systems_table(path)

    assert (unwritten.value.path, unwritten.value.found) == (path, report_observations.schema)
    assert (unread.value.path, unread.value.found) == (path, report_observations.schema)
