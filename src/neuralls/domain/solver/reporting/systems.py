"""The systems view of a report: its observations, each marked held out or not.

An analysis over several reports reads this one table per report, so it never opens a result
directory or a dataset to learn whether a system's matrix lies in its dataset's test fold.

The mark is read from the system's own dataset only, but it holds for every method of the
report: compare and the report refuse a method fitted or trained on another dataset whose fit
folds hold a matrix this dataset holds out, comparing the raw matrices by digest. A held-out
system's matrix was so read by no fit of any method reported on it.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.domain.solver.reporting.observations import OBSERVATION_SCHEMA
from neuralls.shared.types import DatasetId

HELD_OUT_COLUMN = "held_out"
"""True where the system's matrix is in the test fold of its own dataset's pinned split, a
split that keeps each matrix in one fold. No reported method was fitted on such a matrix: one
fitted on another dataset that holds it in a fit fold is refused before it runs."""

SYSTEMS_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    **OBSERVATION_SCHEMA,
    HELD_OUT_COLUMN: pl.Boolean,
}
"""The observation view plus ``held_out``; one row per planned system of a method."""

_MATRIX_KEYS = ["dataset", "matrix_id"]


class MissingSplitRecordError(LookupError):
    """Observations of a dataset whose pinned split the report holds no record of.

    Attributes:
        dataset: The dataset.
    """

    def __init__(self, dataset: DatasetId) -> None:
        self.dataset = dataset
        super().__init__(f"no split record for dataset {dataset!r}")


def systems_frame(
    observations: pl.DataFrame, split_records: Sequence[DatasetSplitRecord]
) -> pl.DataFrame:
    """``observations`` with ``held_out`` from the split record of each row's dataset.

    A single-matrix dataset holds out right-hand sides only, so none of its systems is held out.

    Raises:
        MissingSplitRecordError: A row's dataset has no record in ``split_records``.
    """
    recorded = {str(record.dataset) for record in split_records}
    for dataset in observations["dataset"].unique(maintain_order=True):
        if dataset not in recorded:
            raise MissingSplitRecordError(DatasetId(dataset))
    held_out = pl.DataFrame(
        [
            (str(record.dataset), int(matrix_id))
            for record in split_records
            for matrix_id in record.held_out_matrix_ids()
        ],
        schema={"dataset": pl.String, "matrix_id": pl.Int64},
        orient="row",
    ).with_columns(pl.lit(value=True).alias(HELD_OUT_COLUMN))
    return (
        observations.join(held_out, on=_MATRIX_KEYS, how="left", maintain_order="left")
        .with_columns(pl.col(HELD_OUT_COLUMN).fill_null(value=False))
        .select(list(SYSTEMS_SCHEMA))
    )
