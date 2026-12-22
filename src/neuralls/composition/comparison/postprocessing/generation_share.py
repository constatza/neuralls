"""The share of its fit dataset's generation a report charges a fitted method.

Generation produced every row of the dataset, but a fit inside the comparison reads only the
train fold of the pinned split, so the method is charged that fold's share of the generation's
wall time. A trained model is charged the share of the folds its training read, as its fit
record names them. The held-out test rows are generated for evaluation and never charged to the
fitted artifact. The report charges it, not compare, so a new generation timing reruns only the report.
"""

from __future__ import annotations

from typing import Final, assert_never

from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    TrainedOn,
    TrainedOnSeveral,
    dataset_id_of,
    fold_rows,
)
from neuralls.composition.generation.ports import GenerationTimingReader, SplitStore
from neuralls.domain.solver.models.cost import (
    FitFolds,
    GenerationCost,
    Known,
    NotApplicable,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.platform.storage.generation_timing import GenerationTiming, UnrecordedGeneration
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import CostProvenance

NO_GENERATION_TIMING: Final = "no generation timing is recorded for the fit dataset"
NO_PINNED_SPLIT: Final = "the fit dataset has no pinned split to take the train share of"
NO_TRAIN_ROWS: Final = "the fit dataset's pinned split has no train rows"


def generation_share(
    origin: MethodDataOrigin, splits: SplitStore, timings: GenerationTimingReader
) -> GenerationCost:
    """The generation cost a method of ``origin`` is charged.

    Args:
        origin: What the method fits, if anything.
        splits: Where its fit dataset's pinned split is read from.
        timings: Where its fit dataset's generation timing is read from.

    Raises:
        MissingGenerationTimingError: The fit dataset has no timing file.
        InvalidGenerationTimingError: The fit dataset's kept timing is malformed.
    """
    match origin:
        case NoFitData():
            return NotApplicable()
        case InlineFit(fit_dataset=dataset_dir):
            return _share_of_generation(
                timings.read(dataset_id_of(dataset_dir)), splits.read(dataset_dir), FitFolds.TRAIN
            )
        case CheckpointBased() as trained:
            match trained.training_data():
                case TrainedOn(dataset_dir=dataset_dir, folds=folds):
                    return _share_of_generation(
                        timings.read(dataset_id_of(dataset_dir)), splits.read(dataset_dir), folds
                    )
                case TrainedOnSeveral(reason=reason):
                    return Unavailable(reason)
                case unreachable:
                    assert_never(unreachable)
        case unreachable:
            assert_never(unreachable)


def _share_of_generation(
    timing: GenerationTiming, split: IndexSplit | None, folds: FitFolds
) -> GenerationCost:
    match timing:
        case UnrecordedGeneration():
            return Unavailable(NO_GENERATION_TIMING)
        case ResourceUsage():
            return _share_of_measured(timing, split, folds)
        case unreachable:
            assert_never(unreachable)


def _share_of_measured(
    timing: ResourceUsage, split: IndexSplit | None, folds: FitFolds
) -> GenerationCost:
    if split is None:
        return Unavailable(NO_PINNED_SPLIT)
    if not split.train:
        return Unavailable(NO_TRAIN_ROWS)
    whole = Known(timing.wall_time_seconds, timing.peak_memory_bytes, CostProvenance.HISTORICAL)
    total_rows = len(split.train) + len(split.validation) + len(split.test)
    return TrainShareOfGeneration(
        whole, TrainShare.of_rows(fold_rows(split, folds), total_rows, folds)
    )
