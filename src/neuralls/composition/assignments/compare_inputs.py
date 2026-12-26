"""What a compare stage reads besides its unit: the one resolver the renderer and the runner share.

The renderer declares a ``compare-*`` stage's deps from `compare_inputs`, and the stage checks
the same inputs before it runs (`require_compare_inputs`), so the declared and the read inputs
cannot drift. Paths are absolute: under the sentinel roots when the unit was loaded
symbolically for a render, the machine's own when the stage runs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.case_models import case_trained_models
from neuralls.composition.assignments.compare_units import CaseMethodSpec, case_method_specs
from neuralls.composition.comparison.config_assembler import resolve_dataset_dir
from neuralls.composition.comparison.method_data_origin import (
    Checkpoints,
    InlineFit,
    MethodDataSource,
    NoFitData,
    TrainedModel,
    method_data_source,
)
from neuralls.platform.config.dlkit_bridge import job_profile_files
from neuralls.platform.config.models.comparison import RawLhsSourceModel, RawRhsSourceModel
from neuralls.platform.config.models.dataset_source import source_file
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import iter_checkpoint_refs
from neuralls.platform.config.registry import resolve_dataset_source, resolve_job_config_path
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME

DATASET_FILES_READ = (HDF5_FILENAME, SPLIT_FILENAME, DATASET_MANIFEST_FILENAME)
"""The files compare reads from each dataset directory: the rows, the pinned split it checks
the folds against, and the manifest whose provenance it checks and presents."""

TRAINING_DATASET_FILES_READ = (SPLIT_FILENAME, DATASET_MANIFEST_FILENAME)
"""The files compare reads from the dataset a trained model was fit on: the pinned split its fit
record must still match, and the manifest the method is presented with."""


@dataclass(frozen=True, slots=True)
class CompareInputs:
    """The files a compare stage reads besides its unit, each listed once.

    Attributes:
        configs: The repository configs the unit names: each dataset config or sweep spec,
            then each job config with the dlkit profile files it merges.
        dataset_dirs: Every matrix dataset, then every fit dataset. The method solves or fits
            on their rows, so compare holds them while it runs (`hold_datasets`).
        training_dataset_dirs: Every dataset a loaded model was trained on. The method runs
            from the model's archived checkpoint, not from these rows.
        trained_models: The checkpoint and fit record of every trained model a method loads,
            each an out of its assignment's ``train-*`` stage.
        raw_vectors: The vector files of ``raw_lhs`` and ``raw_rhs`` RHS sources.
    """

    configs: tuple[Path, ...]
    dataset_dirs: tuple[Path, ...]
    training_dataset_dirs: tuple[Path, ...]
    trained_models: tuple[Path, ...]
    raw_vectors: tuple[Path, ...]

    @property
    def dataset_files(self) -> tuple[Path, ...]:
        """What compare reads of each dataset, each file once.

        `DATASET_FILES_READ` of ``dataset_dirs``, then `TRAINING_DATASET_FILES_READ` of
        ``training_dataset_dirs``.
        """
        return unique(
            (
                *(
                    directory / file
                    for directory in self.dataset_dirs
                    for file in DATASET_FILES_READ
                ),
                *(
                    directory / file
                    for directory in self.training_dataset_dirs
                    for file in TRAINING_DATASET_FILES_READ
                ),
            )
        )

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input file, each once."""
        return (*self.configs, *self.dataset_files, *self.trained_models, *self.raw_vectors)


class MissingCompareInputsError(FileNotFoundError):
    """A compare stage's inputs that do not exist.

    Attributes:
        missing: The missing files, in input order.
    """

    def __init__(self, missing: tuple[Path, ...]) -> None:
        listed = ", ".join(f"'{path}'" for path in missing)
        super().__init__(f"The compare stage's inputs {listed} do not exist; build them first.")
        self.missing = missing


def compare_inputs(
    unit: CaseConfig, config_dir: Path, settings: NeurallsSettings, models: TrainedModels
) -> CompareInputs:
    """What the compare stage of ``unit`` reads besides the unit itself.

    Args:
        unit: A compare unit: a case narrowed to one method.
        config_dir: Directory the unit's registry paths resolve relative to.
        settings: The roots its dataset configs are loaded with.
        models: Where the trained models of the unit's case config lie.
    """
    matrix_dirs = (
        resolve_dataset_dir(unit, config_dir, entry.matrix_dataset, settings)
        for entry in (*unit.comparisons, *unit.comparison_sweeps)
    )
    sources = method_sources(unit, config_dir, settings, models)
    trained = trained_models(sources)
    raw_vectors = (
        source.path
        for entry in (*unit.comparisons, *unit.comparison_sweeps)
        if isinstance(source := entry.rhs_source, RawLhsSourceModel | RawRhsSourceModel)
    )
    return CompareInputs(
        configs=unit_configs(unit, config_dir),
        dataset_dirs=unique((*matrix_dirs, *fit_dataset_dirs(sources))),
        training_dataset_dirs=unique(model.dataset_dir for model in trained),
        trained_models=unique(
            path for model in trained for path in (model.files.checkpoint, model.files.fit_record)
        ),
        raw_vectors=unique(raw_vectors),
    )


def unit_configs(unit: CaseConfig, config_dir: Path) -> tuple[Path, ...]:
    """The repository configs ``unit`` names: each dataset config or sweep spec, then each job.

    Each job is followed by the dlkit profile files it merges (`job_profile_files`): compare
    and report load a dlkit job through dlkit's ``load_job``, which reads them. A POD recipe
    names none. The jobs are the case's own and those a checkpoint ref's ``config_path`` names.
    """
    jobs = (
        *(resolve_job_config_path(unit, config_dir, entry.id) for entry in unit.jobs),
        *(
            ref.config_path
            for _, ref in iter_checkpoint_refs(unit.compare.preconditioners)
            if ref.config_path is not None
        ),
    )
    return unique(
        (
            *(
                source_file(resolve_dataset_source(unit, config_dir, entry.id))
                for entry in unit.datasets
            ),
            *(path for job in jobs for path in (job, *job_profile_files(job))),
        )
    )


def require_compare_inputs(inputs: CompareInputs) -> None:
    """Fail unless every input of a compare stage exists.

    Raises:
        MissingCompareInputsError: Naming every missing input.
    """
    missing = tuple(path for path in inputs.files if not path.exists())
    if missing:
        raise MissingCompareInputsError(missing)


type MethodSources = tuple[tuple[CaseMethodSpec, MethodDataSource], ...]
"""Every compare method of a case with what it is built from, in `compare_methods` order."""


def method_sources(
    unit: CaseConfig, config_dir: Path, settings: NeurallsSettings, models: TrainedModels
) -> MethodSources:
    """Every compare method of ``unit`` with its data source, read from configs alone.

    Raises:
        UnknownAssignmentError: A checkpoint ref names an assignment the case does not declare.
    """
    lookup = case_trained_models(unit, config_dir, settings, models)
    return tuple(
        (spec, method_data_source(spec.config, lookup))
        for spec in case_method_specs(unit, config_dir, settings)
    )


def fit_dataset_dirs(sources: MethodSources) -> tuple[Path, ...]:
    """The dataset directory each method fitted inside the comparison reads its train fold from."""
    return unique(directory for _, source in sources for directory in _fit_datasets(source))


def trained_models(sources: MethodSources) -> tuple[TrainedModel, ...]:
    """Every trained model the methods load, each once, in method order."""
    return unique(model for _, source in sources for model in _trained(source))


def _fit_datasets(source: MethodDataSource) -> tuple[Path, ...]:
    """The fit dataset of ``source``: one for a method fitted in the comparison, none otherwise."""
    match source:
        case InlineFit() as fitted:
            return (fitted.fit_dataset,)
        case NoFitData() | Checkpoints():
            return ()
        case _ as unreachable:
            assert_never(unreachable)


def _trained(source: MethodDataSource) -> tuple[TrainedModel, ...]:
    """The trained models ``source`` loads: none unless it loads checkpoints."""
    match source:
        case Checkpoints(models=models):
            return models
        case NoFitData() | InlineFit():
            return ()
        case _ as unreachable:
            assert_never(unreachable)


def unique[T](items: Iterable[T]) -> tuple[T, ...]:
    """``items`` in first-seen order, each once."""
    return tuple(dict.fromkeys(items))
