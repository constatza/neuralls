"""The identity columns every stored table of a report group carries after its own."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from tests.recipe_support import GAUSSIAN

from neuralls.domain.presentation.fact_columns import FACT_COLUMN_DTYPES, MethodFactTable
from neuralls.platform.reporting.figure_metadata import TABLE_SCHEMAS, TableKind
from neuralls.platform.reporting.figure_table import (
    KINDS_WITHOUT_GROUP_COUNTS,
    TABLE_METHOD_KEYS,
    identified_table,
    write_group_table,
)
from neuralls.platform.reporting.table_identity import (
    COUNT_COLUMNS,
    MATRIX_SET_COLUMN,
    REFERENCE_PREFIX,
    RHS_CLASS_COLUMN,
    GroupIdentity,
    MethodPair,
)
from neuralls.shared.rhs_recipe import recipe_key

EXPECTED_FACTS = {
    "family": pl.String,
    "θ": pl.Float64,
    "c": pl.Int64,
    "k": pl.Int64,
    "N": pl.Int64,
}


@pytest.fixture(scope="module")
def method_rows(method_facts: MethodFactTable) -> pl.DataFrame:
    """Each method of the report workload once, in a column named ``name``."""
    return method_facts.frame.select(pl.col(method_facts.key).alias("name"))


@pytest.mark.parametrize("kind", list(TableKind))
def test_a_stored_group_table_states_its_scope_and_the_facts_of_each_method(
    kind: TableKind, method_rows: pl.DataFrame, profile_identity: GroupIdentity, tmp_path: Path
) -> None:
    keys = TABLE_METHOD_KEYS[kind]
    named = [keys.method, keys.reference] if isinstance(keys, MethodPair) else [keys.method]
    table = method_rows.select(
        [
            pl.col("name").alias(column) if column in named else pl.lit(None, dtype).alias(column)
            for column, dtype in TABLE_SCHEMAS[kind].items()
        ]
    )
    path = tmp_path / "table.parquet"

    stored, columns = identified_table(table, kind, profile_identity)
    write_group_table(path, stored)

    reference_facts = (
        {f"{REFERENCE_PREFIX}{name}": dtype for name, dtype in EXPECTED_FACTS.items()}
        if isinstance(keys, MethodPair)
        else {}
    )
    counts = () if kind in KINDS_WITHOUT_GROUP_COUNTS else COUNT_COLUMNS
    written = pl.read_parquet(path)
    assert dict(written.schema) == {
        **TABLE_SCHEMAS[kind],
        MATRIX_SET_COLUMN: pl.String,
        RHS_CLASS_COLUMN: pl.String,
        **EXPECTED_FACTS,
        **reference_facts,
        **dict.fromkeys(counts, pl.Int64),
    }
    assert {column.name: FACT_COLUMN_DTYPES[column.type] for column in columns.facts} == (
        EXPECTED_FACTS
    )
    assert written.select(list(EXPECTED_FACTS)).n_unique() == written.height == 3
    assert written.select(MATRIX_SET_COLUMN, RHS_CLASS_COLUMN).unique().rows() == [
        ("ds", str(recipe_key(GAUSSIAN)))
    ]
