"""The share of its fit dataset's generation a report charges a method."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.comparison.method_data_origin import (
    InlineFit,
    MethodDataOrigin,
    NoFitData,
)
from neuralls.composition.comparison.postprocessing.generation_share import (
    NO_GENERATION_TIMING,
    NO_PINNED_SPLIT,
    NO_TRAIN_ROWS,
    generation_share,
)
from neuralls.domain.solver.models.cost import (
    FitFolds,
    GenerationCost,
    Known,
    NotApplicable,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import CostProvenance, DatasetId
from tests.fakes.generation_timings import InMemoryGenerationTimingStore
from tests.fakes.split_store import InMemorySplitStore

FIT_DATASET = Path("fit-data")
GENERATION = Known(12.5, 1024, CostProvenance.HISTORICAL)
INLINE_FIT = InlineFit(PODCoarseningConfig(dataset_dir=FIT_DATASET))


def _split(train_rows: int, val_rows: int, test_rows: int) -> IndexSplit:
    rows = iter(range(train_rows + val_rows + test_rows))
    return IndexSplit(
        train=tuple(next(rows) for _ in range(train_rows)),
        validation=tuple(next(rows) for _ in range(val_rows)),
        test=tuple(next(rows) for _ in range(test_rows)),
        predict=None,
    )


def _charged(share: float) -> TrainShareOfGeneration:
    return TrainShareOfGeneration(GENERATION, TrainShare(share, FitFolds.TRAIN))


@pytest.mark.parametrize(
    ("origin", "pinned", "timed", "expected"),
    [
        pytest.param(NoFitData(), None, False, NotApplicable(), id="nothing-fitted"),
        pytest.param(INLINE_FIT, (180, 0, 20), True, _charged(0.9), id="train-test"),
        pytest.param(INLINE_FIT, (160, 20, 20), True, _charged(0.8), id="train-val-test"),
        pytest.param(INLINE_FIT, (200, 0, 0), True, _charged(1.0), id="all-train"),
        pytest.param(
            INLINE_FIT, (180, 0, 20), False, Unavailable(NO_GENERATION_TIMING), id="no-timing"
        ),
        pytest.param(INLINE_FIT, None, True, Unavailable(NO_PINNED_SPLIT), id="no-split"),
        pytest.param(INLINE_FIT, (0, 0, 200), True, Unavailable(NO_TRAIN_ROWS), id="empty-train"),
    ],
)
def test_a_fitted_method_is_charged_the_train_share_of_its_fit_datasets_generation(
    origin: MethodDataOrigin,
    pinned: tuple[int, int, int] | None,
    timed: bool,
    expected: GenerationCost,
) -> None:
    splits = InMemorySplitStore({} if pinned is None else {FIT_DATASET: _split(*pinned)})
    timings = InMemoryGenerationTimingStore(
        {DatasetId(FIT_DATASET.name): ResourceUsage(12.5, 1024)} if timed else {}
    )

    assert generation_share(origin, splits, timings) == expected
