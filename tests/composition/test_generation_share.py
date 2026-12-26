"""The share of its fit dataset's generation a report charges a method."""

from __future__ import annotations

from pathlib import Path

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
from neuralls.domain.pipeline.operation import TRAIN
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
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.pipeline_files import subject_address
from neuralls.platform.storage.trained_model import TrainedModelFiles
from neuralls.shared.device import ResourceUsage
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import AssignmentId, CostProvenance, DatasetId
from tests.fakes.generation_timings import InMemoryGenerationTimingStore
from tests.fakes.split_store import InMemorySplitStore

FIT_DATASET = Path("fit-data")
DIGEST = parse_digest("sha256:" + "0" * 64)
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
                    subject_address(CaseConfigKey("case", "config"), TRAIN, f"net{index}"),
                ),
                FitRecord(
                    wall_time_s=1.0,
                    dataset=DatasetId(dataset_dir.name),
                    folds=FitFolds.TRAIN_AND_VALIDATION,
                    data_digest=DIGEST,
                    split_digest=DIGEST,
                    extra_feature_names=(),
                    checkpoint=CheckpointMd5("0" * 32),
                    tracking=Untracked(),
                ),
            )
            for index, dataset_dir in enumerate(dataset_dirs)
        )
    )


MEASURED = ResourceUsage(12.5, 1024)


_CASES: tuple[tuple[MethodDataOrigin, tuple[int, int, int] | None, GenerationCost], ...] = (
    (NoFitData(), None, NotApplicable()),
    (INLINE_FIT, (180, 0, 20), _charged(0.9)),
    (INLINE_FIT, (160, 20, 20), _charged(0.8)),
    (INLINE_FIT, (200, 0, 0), _charged(1.0)),
    (INLINE_FIT, None, Unavailable(NO_PINNED_SPLIT)),
    (INLINE_FIT, (0, 0, 200), Unavailable(NO_TRAIN_ROWS)),
    (
        _trained(FIT_DATASET),
        (160, 20, 20),
        _charged(0.9, FitFolds.TRAIN_AND_VALIDATION),
    ),
    (
        _trained(FIT_DATASET, Path("other-data")),
        (160, 20, 20),
        Unavailable("its models were fit on 2 datasets or folds"),
    ),
)


def test_a_fitted_method_is_charged_the_train_share_of_its_fit_datasets_generation() -> None:
    timings = InMemoryGenerationTimingStore({DatasetId(FIT_DATASET.name): MEASURED})

    def share(origin: MethodDataOrigin, pinned: tuple[int, int, int] | None) -> GenerationCost:
        splits = InMemorySplitStore({} if pinned is None else {FIT_DATASET: _split(*pinned)})
        return generation_share(origin, splits, timings)

    assert [share(origin, pinned) for origin, pinned, _ in _CASES] == [
        expected for _, _, expected in _CASES
    ]
