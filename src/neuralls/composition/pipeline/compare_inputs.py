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

from neuralls.composition.assignments.comparison_resolution import (
    existing_assignment_ids,
    neural_specs_from_assignments,
)
from neuralls.composition.comparison.config_assembler import resolve_dataset_dir
from neuralls.composition.comparison.method_data_origin import (
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    resolve_method_data_origin,
)
from neuralls.platform.config.models.comparison import RawLhsSourceModel, RawRhsSourceModel
from neuralls.platform.config.models.dataset_source import source_file
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.registry import resolve_dataset_source, resolve_job_config_path
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME
from neuralls.shared.types import PreconditionerName

DATASET_FILES_READ = (HDF5_FILENAME, SPLIT_FILENAME, DATASET_MANIFEST_FILENAME)
"""The files compare reads from each dataset directory: the rows, the pinned split it checks
the folds against, and the manifest whose provenance it checks and presents."""


@dataclass(frozen=True, slots=True)
class CompareInputs:
    """The files a compare stage reads besides its unit, each listed once.

    Attributes:
        configs: The repository configs the unit names: each dataset config or sweep spec,
            then each job config.
        dataset_files: `DATASET_FILES_READ` of every matrix dataset and every fit dataset.
        raw_vectors: The vector files of ``raw_lhs`` and ``raw_rhs`` RHS sources.
    """

    configs: tuple[Path, ...]
    dataset_files: tuple[Path, ...]
    raw_vectors: tuple[Path, ...]

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input file, each once."""
        return (*self.configs, *self.dataset_files, *self.raw_vectors)


class MissingCompareInputsError(FileNotFoundError):
    """A compare stage's inputs that do not exist.

    Attributes:
        missing: The missing files, in input order.
    """

    def __init__(self, missing: tuple[Path, ...]) -> None:
        listed = ", ".join(f"'{path}'" for path in missing)
        super().__init__(f"The compare stage's inputs {listed} do not exist; build them first.")
        self.missing = missing


def compare_inputs(unit: CaseConfig, config_dir: Path, settings: NeurallsSettings) -> CompareInputs:
    """What the compare stage of ``unit`` reads besides the unit itself.

    Args:
        unit: A compare unit: a case narrowed to one method.
        config_dir: Directory the unit's registry paths resolve relative to.
        settings: The roots its dataset configs are loaded with.
    """
    matrix_dirs = (
        resolve_dataset_dir(unit, config_dir, entry.matrix_dataset, settings)
        for entry in (*unit.comparisons, *unit.comparison_sweeps)
    )
    fit_dirs = fit_dataset_dirs(unit, config_dir, settings)
    raw_vectors = (
        source.path
        for entry in (*unit.comparisons, *unit.comparison_sweeps)
        if isinstance(source := entry.rhs_source, RawLhsSourceModel | RawRhsSourceModel)
    )
    return CompareInputs(
        configs=unit_configs(unit, config_dir),
        dataset_files=unique(
            directory / file
            for directory in (*matrix_dirs, *fit_dirs)
            for file in DATASET_FILES_READ
        ),
        raw_vectors=unique(raw_vectors),
    )


def unit_configs(unit: CaseConfig, config_dir: Path) -> tuple[Path, ...]:
    """The repository configs ``unit`` names: each dataset config or sweep spec, then each job."""
    return unique(
        (
            *(
                source_file(resolve_dataset_source(unit, config_dir, entry.id))
                for entry in unit.datasets
            ),
            *(resolve_job_config_path(unit, config_dir, entry.id) for entry in unit.jobs),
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


def method_origins(
    unit: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[tuple[PreconditionerName, MethodDataOrigin], ...]:
    """Each method of ``unit`` by name, with what it fits, in case order.

    The methods are the declared preconditioners, then those the unclaimed assignments
    generate; a fitted method reads its fit dataset's train fold.
    """
    declared = tuple(unit.compare.preconditioners)
    generated = neural_specs_from_assignments(
        unit.assignments,
        existing_assignment_ids(declared),
        cfg=unit,
        config_dir=config_dir,
        settings=settings,
    )
    return tuple(
        (PreconditionerName(spec.name), resolve_method_data_origin(spec))
        for spec in (*declared, *generated)
    )


def fit_dataset_dirs(
    unit: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[Path, ...]:
    """The dataset directory each fitted method of ``unit`` reads its train fold from."""
    return unique(
        directory
        for _, origin in method_origins(unit, config_dir, settings)
        for directory in _fit_datasets(origin)
    )


def _fit_datasets(origin: MethodDataOrigin) -> tuple[Path, ...]:
    """The fit dataset of ``origin``: one for a fitted method, none otherwise."""
    match origin:
        case InlineFit() as fitted:
            return (fitted.fit_dataset,)
        case NoFitData():
            return ()
        case _ as unreachable:
            assert_never(unreachable)


def unique[T](items: Iterable[T]) -> tuple[T, ...]:
    """``items`` in first-seen order, each once."""
    return tuple(dict.fromkeys(items))
