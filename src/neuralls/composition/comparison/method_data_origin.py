"""Validated data origin of a resolved comparison method."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from dlkit.infrastructure.types.split import IndexSplit

from neuralls.domain.solver.models.cost import FitFolds
from neuralls.platform.config.models.coarsening import (
    InlineFitCoarseningConfig,
    LocalPODSACoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
)
from neuralls.shared.types import (
    DatasetId,
    InlineFitEvidence,
    MethodDataEvidence,
    NoFitDataEvidence,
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


def fold_rows(split: IndexSplit, folds: FitFolds) -> int:
    """The number of dataset rows in ``folds`` of ``split``: the rows a fit of those folds read."""
    match folds:
        case FitFolds.TRAIN:
            return len(split.train)
        case FitFolds.TRAIN_AND_VALIDATION:
            return len(split.train) + len(split.validation)
        case unreachable:
            assert_never(unreachable)


type MethodDataOrigin = NoFitData | InlineFit


def dataset_id_of(dataset_dir: Path) -> DatasetId:
    """The id of the dataset generated into ``dataset_dir``.

    Generation writes a dataset to ``<data_dir>/<id>`` (`DataConfigFile.id`), so a dataset
    directory's name is the id its generation timing is kept under.
    """
    return DatasetId(dataset_dir.name)


def fit_dataset_id(origin: MethodDataOrigin) -> DatasetId | None:
    """The dataset a fit of ``origin`` read, whose generation it is charged a share of.

    ``None`` for a method with nothing fitted, which is charged no generation.
    """
    match origin:
        case NoFitData():
            return None
        case InlineFit():
            return dataset_id_of(origin.fit_dataset)
        case _ as unreachable:
            assert_never(unreachable)


def origin_evidence(origin: MethodDataOrigin) -> MethodDataEvidence:
    """Project a resolved origin to the path-free evidence stored with a method run."""
    match origin:
        case NoFitData():
            return NoFitDataEvidence()
        case InlineFit():
            return InlineFitEvidence()
        case _ as unreachable:
            assert_never(unreachable)


def resolve_method_data_origin(cfg: PreconditionerConfig) -> MethodDataOrigin:
    """The data a method is built from besides the comparison matrix.

    A POD or learned-local-prolongator method is fitted inside the comparison from its
    dataset; every other method compare builds is built from the matrix alone. Compare
    refuses a method that loads a trained checkpoint before it prepares any
    (`require_checkpoint_free_methods`), so none reaches this function.
    """
    match cfg:
        case AMGPreconditionerConfig(
            coarsening=(PODCoarseningConfig() | LocalPODSACoarseningConfig()) as fitted
        ):
            return InlineFit(fitted)
        case _:
            return NoFitData()
