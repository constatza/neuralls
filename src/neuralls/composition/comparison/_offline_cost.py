"""Generation and fit costs for a validated method data origin.

Generation is always historical: the timing its generation kept in the checkout's ``timings/``,
read before the comparison runs (`input_gate.read_generation_timings`).
The fit is the measured fit of a method fitted inside the comparison, or the recorded wall time of
the training runs a checkpoint came from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, assert_never

from dlkit.infrastructure.types.split import IndexSplit
from mlflow.tracking import MlflowClient

from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    TrainingDataUnavailable,
    VerifiedTrainingDataset,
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
    StageCost,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.platform.tracking.run_duration import run_wall_seconds
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import CostProvenance

NO_GENERATION_TIMING: Final = "no generation timing is recorded for the fit dataset"


def resolve_offline_cost(
    origin: MethodDataOrigin,
    *,
    runs: MlflowClient,
    splits: SplitStore,
    timings: GenerationTimings,
    measured_fit: InlineFitStage,
    run_costs: Mapping[str, Known | Unavailable] | None = None,
) -> OfflineStages:
    """Attribute offline stages to the prepared method's validated dependencies.

    ``measured_fit`` is what the method's fit inside the comparison cost
    (`_method_fit.fit_cost`); it is the fit stage of an `InlineFit` origin. ``timings`` were
    read before the comparison ran, so no timing file is read here.
    """
    return OfflineStages(
        generation=resolve_generation_cost(origin, splits, timings),
        fit=resolve_fit_cost(origin, runs=runs, measured_fit=measured_fit, run_costs=run_costs),
    )


def resolve_fit_cost(
    origin: MethodDataOrigin,
    *,
    runs: MlflowClient,
    measured_fit: InlineFitStage,
    run_costs: Mapping[str, Known | Unavailable] | None = None,
) -> FitStage:
    """The fit stage of ``origin``.

    None for a method with nothing to fit, ``measured_fit`` for one fitted inside the
    comparison, and for a checkpoint each distinct resolved training run summed once; an
    unknown run stays unknown.
    """
    match origin:
        case NoFitData():
            return NotApplicable()
        case InlineFit():
            return measured_fit
        case CheckpointBased():
            return _training_runs_cost(origin, runs=runs, run_costs=run_costs)
        case unreachable:
            assert_never(unreachable)


def _training_runs_cost(
    origin: CheckpointBased,
    *,
    runs: MlflowClient,
    run_costs: Mapping[str, Known | Unavailable] | None,
) -> StageCost:
    refs = origin.checkpoint_refs
    n_unrecorded = sum(ref.resolved_run_id is None for ref in refs)
    if n_unrecorded:
        return Unavailable(
            f"{n_unrecorded} of {len(refs)} checkpoints have no recorded training run"
        )
    run_ids = dict.fromkeys(ref.resolved_run_id for ref in refs if ref.resolved_run_id is not None)
    spans = [
        run_costs[run_id] if run_costs is not None else run_wall_seconds(runs, run_id)
        for run_id in run_ids
    ]
    reasons = [span.reason for span in spans if isinstance(span, Unavailable)]
    if reasons:
        return Unavailable("; ".join(reasons))
    return Known(
        sum(span.wall_time_seconds for span in spans if isinstance(span, Known)),
        None,
        CostProvenance.HISTORICAL,
    )


def resolve_generation_cost(
    origin: MethodDataOrigin, splits: SplitStore, timings: GenerationTimings
) -> GenerationCost:
    """Charge the share of its dataset's generation that the method's fit read.

    Generation produced every row, but a fit reads only some folds of the dataset's pinned
    split: a POD fit inside the comparison the train fold of the split pinned now, a checkpoint
    the folds its job read of the split its run recorded. The held-out test rows are generated for
    evaluation, so they are never charged to the artifact.
    """
    match origin:
        case NoFitData():
            return NotApplicable()
        case InlineFit(fit_dataset=dataset_dir):
            return _share_of_generation(
                timings.get(dataset_id_of(dataset_dir)), splits.read(dataset_dir), FitFolds.TRAIN
            )
        case CheckpointBased(training_data=training_data):
            match training_data:
                case VerifiedTrainingDataset(dataset=dataset_dir, split=pinned, folds=folds):
                    return _share_of_generation(
                        timings.get(dataset_id_of(dataset_dir)), pinned.split, folds
                    )
                case TrainingDataUnavailable(reason=reason):
                    return Unavailable(reason)
                case unreachable:
                    assert_never(unreachable)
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
