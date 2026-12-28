"""A method's facts as table columns: one per catalog key, typed by the key, never by a symbol."""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

from neuralls.domain.presentation.fact_columns import (
    FACT_COLUMN_DTYPES,
    FactColumn,
    IndistinctMethodFactsError,
    column_type,
    method_fact_table,
)
from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    StandaloneMethodPresentation,
    qualify_method,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.qualifier import dataset_qualifier
from neuralls.shared.scientific_description.catalog import (
    COARSE_DIMENSION,
    RANK,
    SMOOTHER_DAMPING,
    make_fact,
)
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.types import GenerationStrategyKind, PreconditionerName

FIT_ROWS = 80
CG_STEPS = 20
"""The iteration count of the shared dataset fixture's one strategy."""
GENERATED_ROWS = 100

type Stored = dict[str, tuple[type[pl.DataType], str | None, object]]
"""Per column: its dtype, its symbol where it states a fact, and the method's value."""


@pytest.fixture(scope="module")
def mixture(dataset_presentation: DatasetPresentation) -> DatasetPresentation:
    """The shared dataset as an equal mixture of truncated-CG errors and Jacobi probes."""
    template = dataset_presentation.generation.strategies[0]
    kinds = (GenerationStrategyKind.CG_ERRORS, GenerationStrategyKind.JACOBI_PROBES)
    strategies = tuple(
        replace(template, kind=kind, rows=GENERATED_ROWS // len(kinds)) for kind in kinds
    )
    return replace(
        dataset_presentation,
        generation=replace(dataset_presentation.generation, strategies=strategies),
    )


@pytest.fixture(scope="module")
def methods(
    dataset_presentation: DatasetPresentation, mixture: DatasetPresentation
) -> dict[str, ConfiguredMethodPresentation]:
    """One method per way a fact reaches a column."""
    return {
        "pod-named-by-its-source": qualify_method(
            ScientificDescription("POD", facts=(make_fact(RANK, 100),)),
            dataset_presentation,
            FIT_ROWS,
        ),
        "trained-on-a-mixture": qualify_method(ScientificDescription("Neural"), mixture, FIT_ROWS),
        "damping-as-a-number": StandaloneMethodPresentation(
            ScientificDescription("SA", facts=(make_fact(SMOOTHER_DAMPING, 0.6),))
        ),
        "damping-as-a-rule": StandaloneMethodPresentation(
            ScientificDescription("SA", facts=(make_fact(SMOOTHER_DAMPING, "auto"),))
        ),
        "realized-coarse-dimension": StandaloneMethodPresentation(
            ScientificDescription("SA", facts=(make_fact(COARSE_DIMENSION, 100),))
        ),
    }


@pytest.fixture(scope="module")
def expected(
    dataset_presentation: DatasetPresentation, mixture: DatasetPresentation
) -> dict[str, Stored]:
    """What each of ``methods`` states: every non-null column of its row."""
    (cg,) = dataset_qualifier(dataset_presentation)
    _, first, second = dataset_qualifier(mixture)
    prefixes = [
        f"fit_data__{part.base_name.lower().replace(' ', '_').replace('-', '_')}__"
        for part in (first, second)
    ]
    return {
        "pod-named-by-its-source": {
            "family": (pl.String, None, "POD-CG"),
            "rank": (pl.Int64, "c", 100),
            "fit_data": (pl.String, None, cg.base_name),
            "fit_data_iteration_count": (pl.Int64, "k", CG_STEPS),
            "fit_data_sample_count": (pl.Int64, "N", FIT_ROWS),
        },
        "trained-on-a-mixture": {
            "family": (pl.String, None, "Neural"),
            "fit_data": (pl.String, None, "Mixture"),
            "fit_data_sample_count": (pl.Int64, "N", GENERATED_ROWS),
            **{
                f"{prefix}{key}": (pl.Int64, symbol, value)
                for prefix in prefixes
                for key, symbol, value in (
                    ("iteration_count", "k", CG_STEPS),
                    ("sample_count", "N", GENERATED_ROWS // 2),
                )
            },
        },
        "damping-as-a-number": {
            "family": (pl.String, None, "SA"),
            "smoother_damping": (pl.Float64, "ωₛ", 0.6),
        },
        "damping-as-a-rule": {
            "family": (pl.String, None, "SA"),
            "smoother_damping_rule": (pl.String, "ωₛ", "auto"),
        },
        "realized-coarse-dimension": {
            "family": (pl.String, None, "SA"),
            "coarse_dimension": (pl.Int64, "c", 100),
        },
    }


def test_each_fact_lies_in_the_column_of_its_key_with_the_dtype_of_its_kind(
    methods: dict[str, ConfiguredMethodPresentation], expected: dict[str, Stored]
) -> None:
    """A fit-data fact is prefixed, a number or a rule fills one of two columns, and two keys
    of one symbol (``rank`` and ``coarse_dimension``, both ``c``) lie in two columns."""
    table = method_fact_table(
        [{PreconditionerName(name): method for name, method in methods.items()}],
        "method",
        pl.String,
    )

    symbols = {
        column.name: column.symbol if isinstance(column, FactColumn) else None
        for column in table.columns
    }
    stated = {
        str(row["method"]): {
            name: (table.frame.schema[name], symbols[name], value)
            for name, value in row.items()
            if name != "method" and value is not None
        }
        for row in table.frame.iter_rows(named=True)
    }
    assert stated == expected
    assert dict(table.frame.schema) == {
        "method": pl.String,
        **{column.name: FACT_COLUMN_DTYPES[column_type(column)] for column in table.columns},
    }


def test_two_methods_of_one_cohort_with_the_same_facts_are_refused_by_their_keys(
    methods: dict[str, ConfiguredMethodPresentation],
) -> None:
    """The same method under two names is one row to a reader; in two cohorts it is not."""
    method = methods["damping-as-a-number"]
    first, other = PreconditionerName("sa"), PreconditionerName("sa-again")

    apart = method_fact_table([{first: method}, {other: method}], "method", pl.String)
    with pytest.raises(IndistinctMethodFactsError) as raised:
        method_fact_table([{first: method, other: method}], "method", pl.String)

    assert (apart.frame["method"].to_list(), raised.value.methods) == (
        [first, other],
        (first, other),
    )
