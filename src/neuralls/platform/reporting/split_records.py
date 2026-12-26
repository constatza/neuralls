"""The ``splits.toml`` report file: what each dataset's pinned split held out.

Written beside the report's figure index from each dataset's pinned ``split.json`` and its
matrix bindings, so train/test separation can be checked from the report alone, without the
dataset directory.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Final

import tomli_w

from neuralls.domain.solver.models.split_record import (
    DatasetSplitRecord,
    MatrixDisjoint,
    SingleMatrixShared,
)

SPLITS_FILE: Final = "splits.toml"
_DATASETS_TABLE: Final = "datasets"
_SINGLE_MATRIX_SHARED: Final = "single_matrix_shared"
_MATRIX_DISJOINT: Final = "matrix_disjoint"


def encode_split_records(records: Iterable[DatasetSplitRecord]) -> bytes:
    """Serialize split records as one TOML table per dataset id."""
    tables = {str(record.dataset): _encode_record(record) for record in records}
    return tomli_w.dumps({_DATASETS_TABLE: tables}).encode("utf-8")


def _encode_record(record: DatasetSplitRecord) -> dict[str, Any]:
    table: dict[str, Any] = {
        "split_digest": record.split_digest,
        "train_rows": record.train_rows,
        "validation_rows": record.validation_rows,
        "test_rows": record.test_rows,
        "fit_matrix_ids": [int(matrix_id) for matrix_id in record.fit_matrix_ids],
        "test_matrix_ids": [int(matrix_id) for matrix_id in record.test_matrix_ids],
    }
    match record.separation:
        case SingleMatrixShared(matrix_id=matrix_id):
            table["separation"] = _SINGLE_MATRIX_SHARED
            table["shared_matrix_id"] = int(matrix_id)
        case MatrixDisjoint():
            table["separation"] = _MATRIX_DISJOINT
    return table
