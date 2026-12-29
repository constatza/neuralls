"""The split record of a dataset: its pinned split described matrix by matrix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.generation.ports import SplitStore
from neuralls.domain.solver.models.split_record import DatasetSplitRecord, build_split_record
from neuralls.platform.storage.manifest import dataset_id_of
from neuralls.shared.digest import content_digest


def pinned_split_record(
    dataset_dir: Path, split: IndexSplit, matrix_sample_index: np.ndarray, store: SplitStore
) -> DatasetSplitRecord:
    """What the pinned ``split`` of the dataset at ``dataset_dir`` holds out, matrix by matrix.

    The build calls it for the split it has just pinned and the report for the one it reads,
    so the members a build records and the held-out mark of a report follow one rule.

    Args:
        dataset_dir: The dataset directory.
        split: The split pinned for it.
        matrix_sample_index: Matrix id of every dataset row.
        store: Where the split file lies, whose digest the record keeps.

    Raises:
        StageInputsStale: The dataset has no pinned split file.
        ValueError: The split puts a row, or a matrix of a multi-matrix dataset, in both the
            fit and the test folds.
    """
    return build_split_record(
        dataset_id_of(dataset_dir),
        content_digest(store.require(dataset_dir)),
        train=split.train,
        validation=split.validation,
        test=split.test,
        matrix_sample_index=matrix_sample_index,
    )
