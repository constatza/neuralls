"""The identity columns every stored table of a report group carries after its own."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from tests.recipe_support import GAUSSIAN

from neuralls.domain.presentation.fact_columns import (
    FACT_COLUMN_DTYPES,
    MATRIX_SET_COLUMN,
    RHS_CLASS_COLUMN,
    MethodFactTable,
    column_type,
)
from neuralls.platform.reporting.figure_metadata import TABLE_SCHEMAS, TableKind
from neuralls.platform.reporting.figure_table import (
    KINDS_WITHOUT_GROUP_COUNTS,
    TABLE_METHOD_KEYS,
    identified_table,
    write_group_table,
)
from neuralls.platform.reporting.table_identity import (
    COUNT_COLUMNS,
    REFERENCE_PREFIX,
    FactColumnClashError,
    GroupIdentity,
    MethodPair,
    with_method_facts,
)
from neuralls.shared.rhs_recipe import recipe_key

EXPECTED_FACTS = {
    "family": pl.String,
    "threshold": pl.Float64,
    "rank": pl.Int64,
    "fit_data": pl.String,
    "fit_data_iteration_count": pl.Int64,
    "fit_data_sample_count": pl.Int64,
}
CLASHING_COLUMN = "rank"
"""A fact column of the report workload's methods."""


@pytest.fixture(scope="module")
def method_rows(method_facts: MethodFactTable) -> pl.DataFrame:
    """Each method of the report workload once, in a column named ``name``."""
    return method_facts.frame.select(pl.col(method_facts.key).alias("name"))


@pytest.fixture(scope="module")
def tables(method_rows: pl.DataFrame) -> dict[TableKind, pl.DataFrame]:
    """A table of every kind with one row per method and nulls in every other column."""
    built: dict[TableKind, pl.DataFrame] = {}
    for kind, schema in TABLE_SCHEMAS.items():
        keys = TABLE_METHOD_KEYS[kind]
        named = [keys.method, keys.reference] if isinstance(keys, MethodPair) else [keys.method]
        built[kind] = method_rows.select(
            [
                pl.col("name").alias(column)
                if column in named
                else pl.lit(None, dtype).alias(column)
                for column, dtype in schema.items()
            ]
        )
    return built


@pytest.fixture(scope="module")
def clashing_table(method_facts: MethodFactTable) -> pl.DataFrame:
    """A table keyed like ``method_facts`` whose own column has the name of a fact column."""
    return method_facts.frame.select(
        method_facts.key, pl.lit(0, dtype=pl.Int64).alias(CLASHING_COLUMN)
    )


@pytest.mark.parametrize("kind", list(TableKind))
def test_a_stored_group_table_states_its_scope_and_the_facts_of_each_method(
    kind: TableKind,
    tables: dict[TableKind, pl.DataFrame],
    profile_identity: GroupIdentity,
    tmp_path: Path,
) -> None:
    keys = TABLE_METHOD_KEYS[kind]
    path = tmp_path / "table.parquet"

    stored, columns = identified_table(tables[kind], kind, profile_identity)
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
    assert {column.name: FACT_COLUMN_DTYPES[column_type(column)] for column in columns.facts} == (
        EXPECTED_FACTS
    )
    assert written.select(list(EXPECTED_FACTS)).n_unique() == written.height == 3
    assert written.select(MATRIX_SET_COLUMN, RHS_CLASS_COLUMN).unique().rows() == [
        ("ds", str(recipe_key(GAUSSIAN)))
    ]


def test_a_table_with_a_column_named_like_a_fact_column_gains_no_facts(
    clashing_table: pl.DataFrame, method_facts: MethodFactTable
) -> None:
    with pytest.raises(FactColumnClashError) as raised:
        with_method_facts(clashing_table, method_facts)

    assert raised.value.columns == (CLASHING_COLUMN,)
