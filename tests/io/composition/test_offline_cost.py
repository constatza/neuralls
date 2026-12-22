"""Offline costs are charged only to validated method data dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.infrastructure.types.split import IndexSplit
from mlflow.tracking import MlflowClient

from neuralls.composition.comparison._offline_cost import (
    NO_GENERATION_TIMING,
    resolve_fit_cost,
    resolve_generation_cost,
    resolve_offline_cost,
)
from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    InlineFit,
    NoFitData,
    PinnedSplit,
    TrainingDataUnavailable,
    VerifiedTrainingDataset,
)
from neuralls.domain.solver.models.cost import (
    FitFolds,
    Known,
    NotApplicable,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.platform.config.models.checkpoint_refs import NeuralCheckpointRef
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.storage.generation_timing import DatasetGenerationTiming
from neuralls.platform.tracking.services import MlflowTrackingServices
from neuralls.shared.types import CostProvenance
from tests.fakes.generation_timings import InMemoryGenerationTimingStore
from tests.fakes.mlflow_client import FAKE_STORE, FakeMlflowClient
from tests.fakes.split_store import InMemorySplitStore

GENERATION_SECONDS = 12.5
WHOLE_GENERATION = Known(GENERATION_SECONDS, 1024, CostProvenance.HISTORICAL)
CUBE_SHARE = TrainShare(0.9, FitFolds.TRAIN)
TRAINING_SECONDS = 90.5
START_MS = 10_000
MEASURED_FIT = Known(0.75, 2048, CostProvenance.MEASURED)


@pytest.fixture
def fake_store(tmp_path: Path) -> FakeMlflowClient:
    return FakeMlflowClient(artifact_root=tmp_path / "artifacts")


@pytest.fixture
def runs(fake_store: FakeMlflowClient) -> MlflowClient:
    return MlflowTrackingServices(client_factory=fake_store).client(FAKE_STORE)


@pytest.fixture
def dataset_dir() -> Path:
    return Path("fit-data")


@pytest.fixture
def timings(dataset_dir: Path) -> InMemoryGenerationTimingStore:
    return InMemoryGenerationTimingStore(
        {dataset_dir: DatasetGenerationTiming(GENERATION_SECONDS, 1024)}
    )


def _split(train_rows: int, val_rows: int, test_rows: int) -> IndexSplit:
    rows = iter(range(train_rows + val_rows + test_rows))
    return IndexSplit(
        train=tuple(next(rows) for _ in range(train_rows)),
        validation=tuple(next(rows) for _ in range(val_rows)),
        test=tuple(next(rows) for _ in range(test_rows)),
        predict=None,
    )


def _verified(
    dataset_dir: Path, folds: tuple[int, int, int] = (180, 0, 20), fit: FitFolds = FitFolds.TRAIN
) -> VerifiedTrainingDataset:
    return VerifiedTrainingDataset(
        dataset_dir, "sha256:verified", PinnedSplit(_split(*folds), "sha256:split"), fit
    )


@pytest.fixture
def splits(dataset_dir: Path) -> InMemorySplitStore:
    return InMemorySplitStore({dataset_dir: _split(180, 0, 20)})


def _ref(run_id: str | None) -> NeuralCheckpointRef:
    return NeuralCheckpointRef(checkpoint_path=Path("model.ckpt"), resolved_run_id=run_id)


def _finished_run(store: FakeMlflowClient, seconds: float = TRAINING_SECONDS) -> str:
    return store.add_run(
        "trained", start_time_ms=START_MS, end_time_ms=START_MS + round(seconds * 1000)
    )


def test_no_fit_data_has_no_offline_cost(runs: MlflowClient) -> None:
    assert resolve_offline_cost(
        NoFitData(),
        runs=runs,
        splits=InMemorySplitStore(),
        timings=InMemoryGenerationTimingStore(),
        measured_fit=NotApplicable(),
    ) == OfflineStages(NotApplicable(), NotApplicable())


def test_inline_fit_charges_its_train_share_of_generation_and_its_measured_fit(
    dataset_dir: Path,
    runs: MlflowClient,
    splits: InMemorySplitStore,
    timings: InMemoryGenerationTimingStore,
) -> None:
    assert resolve_offline_cost(
        InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir)),
        runs=runs,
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
        InMemoryGenerationTimingStore(),
    ) == Unavailable(NO_GENERATION_TIMING)


@pytest.mark.parametrize(
    ("folds", "fit", "share", "charged_seconds"),
    [
        pytest.param((180, 0, 20), FitFolds.TRAIN, 0.9, 11.25, id="pod-train-test"),
        pytest.param((160, 20, 20), FitFolds.TRAIN, 0.8, 10.0, id="pod-train-val-test"),
        pytest.param(
            (160, 20, 20), FitFolds.TRAIN_AND_VALIDATION, 0.9, 11.25, id="neural-train-val-test"
        ),
        pytest.param(
            (180, 0, 20), FitFolds.TRAIN_AND_VALIDATION, 0.9, 11.25, id="neural-train-test"
        ),
        pytest.param((200, 0, 0), FitFolds.TRAIN, 1.0, GENERATION_SECONDS, id="pod-all-train"),
    ],
)
def test_a_fit_is_charged_the_share_of_generation_in_the_folds_it_read(
    dataset_dir: Path,
    timings: InMemoryGenerationTimingStore,
    folds: tuple[int, int, int],
    fit: FitFolds,
    share: float,
    charged_seconds: float,
) -> None:
    origin = CheckpointBased((_ref("run"),), _verified(dataset_dir, folds, fit))
    expected = TrainShareOfGeneration(WHOLE_GENERATION, TrainShare(share, fit))

    assert resolve_generation_cost(origin, InMemorySplitStore(), timings) == expected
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
    timings: InMemoryGenerationTimingStore,
    pinned: tuple[int, int, int] | None,
    reason: str,
) -> None:
    splits = InMemorySplitStore({} if pinned is None else {dataset_dir: _split(*pinned)})

    assert resolve_generation_cost(
        InlineFit(PODCoarseningConfig(dataset_dir=dataset_dir)), splits, timings
    ) == Unavailable(reason)


def test_unverified_checkpoint_never_charges_nearby_dataset(
    dataset_dir: Path,
    fake_store: FakeMlflowClient,
    runs: MlflowClient,
    splits: InMemorySplitStore,
    timings: InMemoryGenerationTimingStore,
) -> None:
    run_id = _finished_run(fake_store)
    origin = CheckpointBased((_ref(run_id),), TrainingDataUnavailable("no dataset identity"))
    assert resolve_offline_cost(
        origin, runs=runs, splits=splits, timings=timings, measured_fit=NotApplicable()
    ) == OfflineStages(
        Unavailable("no dataset identity"),
        Known(TRAINING_SECONDS, None, CostProvenance.HISTORICAL),
    )


def test_multiple_checkpoints_deduplicate_dataset_and_training_run(
    dataset_dir: Path,
    fake_store: FakeMlflowClient,
    runs: MlflowClient,
    splits: InMemorySplitStore,
    timings: InMemoryGenerationTimingStore,
) -> None:
    run_id = _finished_run(fake_store)
    origin = CheckpointBased((_ref(run_id), _ref(run_id)), _verified(dataset_dir))
    assert resolve_offline_cost(
        origin, runs=runs, splits=splits, timings=timings, measured_fit=NotApplicable()
    ) == OfflineStages(
        TrainShareOfGeneration(WHOLE_GENERATION, CUBE_SHARE),
        Known(TRAINING_SECONDS, None, CostProvenance.HISTORICAL),
    )


def test_distinct_training_runs_add_their_wall_times(
    fake_store: FakeMlflowClient, runs: MlflowClient
) -> None:
    first = _finished_run(fake_store)
    second = _finished_run(fake_store, 30.0)
    origin = CheckpointBased(
        (_ref(first), _ref(second)), TrainingDataUnavailable("different datasets")
    )
    assert resolve_fit_cost(origin, runs=runs, measured_fit=NotApplicable()) == Known(
        TRAINING_SECONDS + 30.0, None, CostProvenance.HISTORICAL
    )


@pytest.mark.parametrize(
    ("run_id", "reason"),
    [
        (None, "1 of 1 checkpoints have no recorded training run"),
        ("gone", "run gone cannot be read: Run 'gone' not found"),
    ],
    ids=["no-recorded-run", "missing-run"],
)
def test_a_checkpoint_without_a_readable_training_run_has_unavailable_fit_cost(
    runs: MlflowClient, run_id: str | None, reason: str
) -> None:
    origin = CheckpointBased((_ref(run_id),), TrainingDataUnavailable("no dataset identity"))

    assert resolve_fit_cost(origin, runs=runs, measured_fit=NotApplicable()) == Unavailable(reason)
