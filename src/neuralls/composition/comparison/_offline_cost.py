"""Generation and fit costs for a validated method data origin.

Generation is always historical: the timing its generation kept in the checkout's ``timings/``,
read before the comparison runs (`input_gate.read_generation_timings`).
The fit is the measured fit of a method fitted inside the comparison.
"""

from __future__ import annotations

from typing import Final, assert_never

from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.comparison.method_data_origin import (
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    dataset_id_of,
    fold_rows,
)
from neuralls.composition.generation.ports import GenerationTimings, SplitStore
from neuralls.domain.solver.models.cost import (
    FitFolds,
    FitStage,
    GenerationCost,
    InlineFitStage,
    Known,
    NotApplicable,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import CostProvenance

NO_GENERATION_TIMING: Final = "no generation timing is recorded for the fit dataset"


def resolve_offline_cost(
    origin: MethodDataOrigin,
    *,
    splits: SplitStore,
    timings: GenerationTimings,
    measured_fit: InlineFitStage,
) -> OfflineStages:
    """Attribute offline stages to the prepared method's validated dependencies.

    ``measured_fit`` is what the method's fit inside the comparison cost
    (`_method_fit.fit_cost`); it is the fit stage of an `InlineFit` origin. ``timings`` were
    read before the comparison ran, so no timing file is read here.
    """
    return OfflineStages(
        generation=resolve_generation_cost(origin, splits, timings),
        fit=resolve_fit_cost(origin, measured_fit=measured_fit),
    )


def resolve_fit_cost(origin: MethodDataOrigin, *, measured_fit: InlineFitStage) -> FitStage:
    """The fit stage of ``origin``: none for a method with nothing to fit, else ``measured_fit``."""
    match origin:
        case NoFitData():
            return NotApplicable()
        case InlineFit():
            return measured_fit
        case unreachable:
            assert_never(unreachable)


def resolve_generation_cost(
    origin: MethodDataOrigin, splits: SplitStore, timings: GenerationTimings
) -> GenerationCost:
    """Charge the share of its dataset's generation that the method's fit read.

    Generation produced every row, but a fit inside the comparison reads only the train fold of
    the split pinned now. The held-out test rows are generated for evaluation, so they are never
    charged to the fitted artifact.
    """
    match origin:
        case NoFitData():
            return NotApplicable()
        case InlineFit(fit_dataset=dataset_dir):
            return _share_of_generation(
                timings.get(dataset_id_of(dataset_dir)), splits.read(dataset_dir), FitFolds.TRAIN
            )
        case unreachable:
            assert_never(unreachable)


def _share_of_generation(
    timing: ResourceUsage | None, split: IndexSplit | None, folds: FitFolds
) -> GenerationCost:
    if timing is None:
        return Unavailable(NO_GENERATION_TIMING)
    if split is None:
        return Unavailable("the fit dataset has no pinned split to take the train share of")
    if not split.train:
        return Unavailable("the fit dataset's pinned split has no train rows")
    whole = Known(timing.wall_time_seconds, timing.peak_memory_bytes, CostProvenance.HISTORICAL)
    total_rows = len(split.train) + len(split.validation) + len(split.test)
    return TrainShareOfGeneration(
        whole, TrainShare.of_rows(fold_rows(split, folds), total_rows, folds)
    )
