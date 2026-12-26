"""Generation pins a deterministic, matrix-group-aware split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuralls.composition.generation.split_pinning import pin_split, plan_split
from neuralls.platform.config.models.data_models import SplitConfig
from tests.fakes.split_store import InMemorySplitStore

_CFG = SplitConfig(test_ratio=0.2, val_ratio=0.2, seed=20240521)
_DATASET = Path("dataset")


@pytest.fixture
def many_matrix_index() -> np.ndarray:
    # Matrix 0 has 3 rows, matrix 1 has 2 rows, matrix 2 has 1 row.
    return np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)


def test_a_single_matrix_is_split_by_rows_in_the_configured_ratios() -> None:
    """The ratios differ, so swapping them would show."""
    cfg = SplitConfig(test_ratio=0.2, val_ratio=0.1, seed=20240521)
    one_matrix = np.zeros(10, dtype=np.int64)

    planned = plan_split(one_matrix, cfg)

    assert (len(planned.train), len(planned.validation), len(planned.test)) == (7, 1, 2)
    assert sorted((*planned.train, *planned.validation, *planned.test)) == list(range(10))
    assert plan_split(one_matrix, cfg) == planned


def test_many_matrix_keeps_each_matrixs_rows_together(many_matrix_index: np.ndarray) -> None:
    planned = plan_split(many_matrix_index, _CFG)

    fold_by_row = {
        row: fold
        for fold, rows in (
            ("train", planned.train),
            ("validation", planned.validation),
            ("test", planned.test),
            ("predict", planned.predict or ()),
        )
        for row in rows
    }
    for matrix_id in np.unique(many_matrix_index):
        rows = np.flatnonzero(many_matrix_index == matrix_id)
        assert len({fold_by_row[int(row)] for row in rows}) == 1


def test_changed_config_replaces_the_split(many_matrix_index: np.ndarray) -> None:
    store = InMemorySplitStore()
    pin_split(_DATASET, plan_split(many_matrix_index, _CFG), _CFG, store)
    other = SplitConfig(test_ratio=0.5, val_ratio=0.0, seed=1)
    replaced = plan_split(many_matrix_index, other)

    pin_split(_DATASET, replaced, other, store)

    assert store.read(_DATASET) == replaced
    assert store.writes == [_DATASET, _DATASET]
