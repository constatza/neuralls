"""The share of its fit dataset's generation a report charges a method."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    RecordedModel,
    TrainedModel,
)
from neuralls.composition.comparison.postprocessing.generation_share import (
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
from neuralls.domain.solver.models.fit_record import CheckpointMd5, FitRecord, Untracked
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.storage.trained_model import TrainedModelFiles
from neuralls.shared.device import ResourceUsage
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import AssignmentId, CostProvenance, DatasetId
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


def _charged(share: float, folds: FitFolds = FitFolds.TRAIN) -> TrainShareOfGeneration:
    return TrainShareOfGeneration(GENERATION, TrainShare(share, folds))


def _trained(*dataset_dirs: Path) -> CheckpointBased:
    """A method loading one model per dataset, each trained on its train and validation folds."""
    return CheckpointBased(
        tuple(
            RecordedModel(
                TrainedModel(
                    AssignmentId(f"net{index}"),
                    TrainedModelFiles(Path("model.ckpt"), Path("fit.toml")),
                    dataset_dir,
                ),
                FitRecord(
                    wall_time_s=1.0,
                    dataset=DatasetId(dataset_dir.name),
                    folds=FitFolds.TRAIN_AND_VALIDATION,
                    split_digest=parse_digest("sha256:" + "0" * 64),
                    extra_feature_names=(),
                    checkpoint=CheckpointMd5("0" * 32),
                    tracking=Untracked(),
                ),
            )
            for index, dataset_dir in enumerate(dataset_dirs)
        )
    )


MEASURED = ResourceUsage(12.5, 1024)


@pytest.mark.parametrize(
    ("origin", "pinned", "timing", "expected"),
    [
        pytest.param(NoFitData(), None, MEASURED, NotApplicable(), id="nothing-fitted"),
        pytest.param(INLINE_FIT, (180, 0, 20), MEASURED, _charged(0.9), id="train-test"),
        pytest.param(INLINE_FIT, (160, 20, 20), MEASURED, _charged(0.8), id="train-val-test"),
        pytest.param(INLINE_FIT, (200, 0, 0), MEASURED, _charged(1.0), id="all-train"),
        pytest.param(INLINE_FIT, None, MEASURED, Unavailable(NO_PINNED_SPLIT), id="no-split"),
        pytest.param(
            INLINE_FIT, (0, 0, 200), MEASURED, Unavailable(NO_TRAIN_ROWS), id="empty-train"
        ),
        pytest.param(
            _trained(FIT_DATASET),
            (160, 20, 20),
            MEASURED,
            _charged(0.9, FitFolds.TRAIN_AND_VALIDATION),
            id="trained-on-train-and-validation",
        ),
        pytest.param(
            _trained(FIT_DATASET, Path("other-data")),
            (160, 20, 20),
            MEASURED,
            Unavailable("its models were fit on 2 datasets or folds"),
            id="trained-on-several-datasets",
        ),
    ],
)
def test_a_fitted_method_is_charged_the_train_share_of_its_fit_datasets_generation(
    origin: MethodDataOrigin,
    pinned: tuple[int, int, int] | None,
    timing: ResourceUsage,
    expected: GenerationCost,
) -> None:
    splits = InMemorySplitStore({} if pinned is None else {FIT_DATASET: _split(*pinned)})
    timings = InMemoryGenerationTimingStore({DatasetId(FIT_DATASET.name): timing})

    assert generation_share(origin, splits, timings) == expected
