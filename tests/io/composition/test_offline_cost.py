"""Offline costs are charged only to validated method data dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.comparison._offline_cost import (
    NO_GENERATION_TIMING,
    resolve_generation_cost,
    resolve_offline_cost,
)
from neuralls.composition.comparison.method_data_origin import (
    InlineFit,
    NoFitData,
)
from neuralls.composition.generation.ports import GenerationTimings
from neuralls.domain.solver.models.cost import (
    FitFolds,
    Known,
    NotApplicable,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import CostProvenance, DatasetId
from tests.fakes.split_store import InMemorySplitStore

GENERATION_SECONDS = 12.5
WHOLE_GENERATION = Known(GENERATION_SECONDS, 1024, CostProvenance.HISTORICAL)
CUBE_SHARE = TrainShare(0.9, FitFolds.TRAIN)
MEASURED_FIT = Known(0.75, 2048, CostProvenance.MEASURED)


@pytest.fixture
def dataset_dir() -> Path:
    return Path("fit-data")


@pytest.fixture
def timings(dataset_dir: Path) -> GenerationTimings:
    return {DatasetId(dataset_dir.name): ResourceUsage(GENERATION_SECONDS, 1024)}


def _split(train_rows: int, val_rows: int, test_rows: int) -> IndexSplit:
    rows = iter(range(train_rows + val_rows + test_rows))
    return IndexSplit(
        train=tuple(next(rows) for _ in range(train_rows)),
        validation=tuple(next(rows) for _ in range(val_rows)),
        test=tuple(next(rows) for _ in range(test_rows)),
        predict=None,
    )


@pytest.fixture
def splits(dataset_dir: Path) -> InMemorySplitStore:
    return InMemorySplitStore({dataset_dir: _split(180, 0, 20)})


def test_no_fit_data_has_no_offline_cost() -> None:
    assert resolve_offline_cost(
        NoFitData(),
        splits=InMemorySplitStore(),
        timings={},
        measured_fit=NotApplicable(),
    ) == OfflineStages(NotApplicable(), NotApplicable())


def test_inline_fit_charges_its_train_share_of_generation_and_its_measured_fit(
    dataset_dir: Path,
    splits: InMemorySplitStore,
    timings: GenerationTimings,
) -> None:
    assert resolve_offline_cost(
        InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir)),
        splits=splits,
        timings=timings,
        measured_fit=MEASURED_FIT,
    ) == (OfflineStages(TrainShareOfGeneration(WHOLE_GENERATION, CUBE_SHARE), MEASURED_FIT))


def test_a_dataset_without_a_recorded_timing_has_unavailable_generation(
    dataset_dir: Path, splits: InMemorySplitStore
) -> None:
    assert resolve_generation_cost(
        InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir)),
        splits,
        {},
    ) == Unavailable(NO_GENERATION_TIMING)


@pytest.mark.parametrize(
    ("folds", "share", "charged_seconds"),
    [
        pytest.param((180, 0, 20), 0.9, 11.25, id="train-test"),
        pytest.param((160, 20, 20), 0.8, 10.0, id="train-val-test"),
        pytest.param((200, 0, 0), 1.0, GENERATION_SECONDS, id="all-train"),
    ],
)
def test_an_inline_fit_is_charged_the_train_share_of_generation(
    dataset_dir: Path,
    timings: GenerationTimings,
    folds: tuple[int, int, int],
    share: float,
    charged_seconds: float,
) -> None:
    origin = InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir))
    splits = InMemorySplitStore({dataset_dir: _split(*folds)})
    expected = TrainShareOfGeneration(WHOLE_GENERATION, TrainShare(share, FitFolds.TRAIN))

    assert resolve_generation_cost(origin, splits, timings) == expected
    assert expected.charged().wall_time_seconds == pytest.approx(charged_seconds)


@pytest.mark.parametrize(
    ("pinned", "reason"),
    [
        pytest.param(
            None,
            "the fit dataset has no pinned split to take the train share of",
            id="no-split",
        ),
        pytest.param(
            (0, 0, 200), "the fit dataset's pinned split has no train rows", id="empty-train"
        ),
    ],
)
def test_an_inline_fit_without_a_train_fold_has_no_generation_charge(
    dataset_dir: Path,
    timings: GenerationTimings,
    pinned: tuple[int, int, int] | None,
    reason: str,
) -> None:
    splits = InMemorySplitStore({} if pinned is None else {dataset_dir: _split(*pinned)})

    assert resolve_generation_cost(
        InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir)), splits, timings
    ) == Unavailable(reason)
