"""The data a comparison method is built from besides the comparison matrix.

Two steps, so a render can name a method's inputs without reading a file: a method's
`MethodDataSource` comes from its config and its case alone (which dataset a fit reads, which
trained models it loads and where their files lie); its `MethodDataOrigin` is that source with
each trained model's fit record read back (`composition/comparison/trained_methods.py`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from dlkit.infrastructure.types.split import IndexSplit

from neuralls.domain.solver.models.cost import FitFolds, FitRecord, Known
from neuralls.platform.config.models.checkpoint_refs import CheckpointRefBearing
from neuralls.platform.config.models.coarsening import (
    InlineFitCoarseningConfig,
    LocalPODSACoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
)
from neuralls.platform.storage.trained_model import TrainedModelFiles
from neuralls.shared.types import (
    AssignmentId,
    CheckpointEvidence,
    DatasetId,
    InlineFitEvidence,
    MethodDataEvidence,
    NoFitDataEvidence,
    PreconditionerName,
)


@dataclass(frozen=True, slots=True)
class NoFitData:
    """A method built only from the comparison matrix."""


@dataclass(frozen=True, slots=True)
class InlineFit:
    """A coarse space fitted once inside the comparison, before the timed setups.

    A POD basis from the train-fold snapshots, or a learned local prolongator from the
    train-fold matrices. Carries the coarsening it fits, so the dataset and what of it the fit
    reads are never re-derived from the method config.
    """

    coarsening: InlineFitCoarseningConfig

    @property
    def fit_dataset(self) -> Path:
        """The dataset whose train fold the fit reads."""
        return Path(self.coarsening.dataset_dir)


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """The model an assignment's ``train-*`` stage writes, as its case names it.

    Attributes:
        assignment: The assignment.
        files: Its checkpoint and fit record.
        dataset_dir: The dataset the assignment trains on.
    """

    assignment: AssignmentId
    files: TrainedModelFiles
    dataset_dir: Path


type TrainedModelLookup = Callable[[AssignmentId], TrainedModel]
"""The trained model of an assignment of the case.

Raises `UnknownAssignmentError` for an assignment the case does not declare.
"""


@dataclass(frozen=True, slots=True)
class Checkpoints:
    """A method that loads trained models: what it loads, before any file is read.

    Attributes:
        models: Each distinct model its checkpoint refs bind, in ref order; at least one.
    """

    models: tuple[TrainedModel, ...]

    def __post_init__(self) -> None:
        """Reject a checkpoint method that loads no model."""
        if not self.models:
            raise ValueError("a checkpoint method loads at least one trained model")


type MethodDataSource = NoFitData | InlineFit | Checkpoints
"""What a method is built from, from its config and case alone: safe to resolve in a render."""


@dataclass(frozen=True, slots=True)
class RecordedModel:
    """A trained model with the fit record its training wrote, checked against its dataset.

    Attributes:
        model: The model.
        record: Its fit record.
    """

    model: TrainedModel
    record: FitRecord


@dataclass(frozen=True, slots=True)
class TrainedOn:
    """Every model of a checkpoint method was fit on the same folds of one dataset."""

    dataset_dir: Path
    folds: FitFolds


@dataclass(frozen=True, slots=True)
class TrainedOnSeveral:
    """The models of a checkpoint method were fit on different datasets or folds."""

    reason: str


type TrainingData = TrainedOn | TrainedOnSeveral


@dataclass(frozen=True, slots=True)
class CheckpointBased:
    """A method built from trained models, each with its fit record read back.

    Attributes:
        models: Each model it loads, in ref order; at least one.
    """

    models: tuple[RecordedModel, ...]

    def __post_init__(self) -> None:
        """Reject a checkpoint method that loads no model."""
        if not self.models:
            raise ValueError("a checkpoint method loads at least one trained model")

    def fit_cost(self) -> Known:
        """The fit stage its records charge: the wall times of its trainings, summed."""
        costs = [recorded.record.fit_cost() for recorded in self.models]
        return Known(sum(cost.wall_time_seconds for cost in costs), None, costs[0].provenance)

    def training_data(self) -> TrainingData:
        """The one dataset and folds every model was fit on, if they share them."""
        fits = {(recorded.model.dataset_dir, recorded.record.folds) for recorded in self.models}
        match tuple(fits):
            case ((dataset_dir, folds),):
                return TrainedOn(dataset_dir, folds)
            case several:
                return TrainedOnSeveral(f"its models were fit on {len(several)} datasets or folds")


def fold_rows(split: IndexSplit, folds: FitFolds) -> int:
    """The number of dataset rows in ``folds`` of ``split``: the rows a fit of those folds read."""
    match folds:
        case FitFolds.TRAIN:
            return len(split.train)
        case FitFolds.TRAIN_AND_VALIDATION:
            return len(split.train) + len(split.validation)
        case unreachable:
            assert_never(unreachable)


type MethodDataOrigin = NoFitData | InlineFit | CheckpointBased
"""What a method is built from, its trained models' fit records read and checked."""


def dataset_id_of(dataset_dir: Path) -> DatasetId:
    """The id of the dataset generated into ``dataset_dir``.

    Generation writes a dataset to ``<data_dir>/<id>`` (`DataConfigFile.id`), so a dataset
    directory's name is the id its generation timing is kept under.
    """
    return DatasetId(dataset_dir.name)


def origin_evidence(origin: MethodDataOrigin) -> MethodDataEvidence:
    """Project a resolved origin to the path-free evidence stored with a method run."""
    match origin:
        case NoFitData():
            return NoFitDataEvidence()
        case InlineFit():
            return InlineFitEvidence()
        case CheckpointBased():
            return CheckpointEvidence()
        case _ as unreachable:
            assert_never(unreachable)


class UnboundCheckpointError(ValueError):
    """A checkpoint ref that names no assignment: no ``train-*`` stage writes its model.

    Attributes:
        method: The method bearing the ref.
        label: The ref's place in the method (empty for the method itself).
    """

    def __init__(self, method: PreconditionerName, label: str) -> None:
        place = f" ({label})" if label else ""
        super().__init__(
            f"Method '{method}' loads a checkpoint{place} that names no assignment; a trained "
            "model is the output of an assignment of the case."
        )
        self.method = method
        self.label = label


def method_data_source(cfg: PreconditionerConfig, trained: TrainedModelLookup) -> MethodDataSource:
    """What ``cfg`` is built from besides the comparison matrix, from its config alone.

    A POD or learned-local-prolongator method is fitted inside the comparison from its dataset;
    a method whose checkpoint refs bind assignments loads their trained models; every other
    method is built from the matrix alone.

    Raises:
        UnboundCheckpointError: A checkpoint ref names no assignment.
        UnknownAssignmentError: A checkpoint ref names an assignment the case does not declare.
    """
    match cfg:
        case AMGPreconditionerConfig(
            coarsening=(PODCoarseningConfig() | LocalPODSACoarseningConfig()) as fitted
        ):
            return InlineFit(fitted)
        case CheckpointRefBearing() if cfg.checkpoint_refs():
            return Checkpoints(
                tuple(
                    dict.fromkeys(
                        trained(_bound_assignment(cfg, label, ref.assignment))
                        for label, ref in cfg.checkpoint_refs()
                    )
                )
            )
        case _:
            return NoFitData()


def _bound_assignment(
    cfg: PreconditionerConfig, label: str, assignment: str | None
) -> AssignmentId:
    match assignment:
        case str():
            return AssignmentId(assignment)
        case None:
            raise UnboundCheckpointError(PreconditionerName(cfg.name), label)
