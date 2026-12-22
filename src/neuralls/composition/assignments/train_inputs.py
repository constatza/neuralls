"""What a train stage reads besides its unit: the one resolver the renderer and the runner share.

The renderer declares a ``train-*`` stage's deps from `train_inputs`, and the stage checks the
same inputs before it trains (`require_train_inputs`), so the declared and the read inputs
cannot drift. Paths are absolute: under the sentinel roots when the unit was loaded
symbolically for a render, the machine's own when the stage runs.

dlkit merges every ``DLKIT_*`` environment variable into each job it loads, so with one set
the job and profile files would not be the stage's whole input: render and training refuse to
run (`require_no_dlkit_overrides`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from neuralls.composition.assignments.train_units import TrainUnit
from neuralls.composition.comparison.config_assembler import dataset_directory
from neuralls.platform.config.dlkit_bridge import job_profile_files
from neuralls.platform.config.loaders import TRACKING_CONFIG
from neuralls.platform.config.models.dataset_source import source_file
from neuralls.platform.config.registry import ResolvedAssignmentBinding, get_assignment_binding
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME

TRAIN_DATASET_FILES: Final = (HDF5_FILENAME, SPLIT_FILENAME, DATASET_MANIFEST_FILENAME)
"""The files training reads from its dataset directory: the rows, the pinned split whose
train and validation folds it fits on, and the manifest its run is described from."""

DLKIT_VARIABLE_PREFIX: Final = "DLKIT_"
"""The prefix of the environment variables dlkit merges into every job it loads."""


@dataclass(frozen=True, slots=True)
class TrainInputs:
    """The files a train stage reads besides its unit.

    Attributes:
        binding: The assignment's job config and dataset source.
        profiles: The dlkit profile files the job merges (`job_profile_files`).
        tracking_config: The shared dlkit tracking config, `TRACKING_CONFIG` of the checkout.
        dataset_dir: The assignment's dataset directory.
    """

    binding: ResolvedAssignmentBinding
    profiles: tuple[Path, ...]
    tracking_config: Path
    dataset_dir: Path

    @property
    def split(self) -> Path:
        """The dataset's pinned split, whose digest the fit record keeps."""
        return self.dataset_dir / SPLIT_FILENAME

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input file, each once.

        The job, its profiles, the dataset config or sweep spec, the tracking config, then
        `TRAIN_DATASET_FILES` of the dataset.
        """
        files = (
            self.binding.job_config_path,
            *self.profiles,
            source_file(self.binding.data_source),
            self.tracking_config,
            *(self.dataset_dir / name for name in TRAIN_DATASET_FILES),
        )
        return tuple(dict.fromkeys(files))


class MissingTrainInputsError(FileNotFoundError):
    """A train stage's inputs that do not exist.

    Attributes:
        missing: The missing files, in input order.
    """

    def __init__(self, missing: tuple[Path, ...]) -> None:
        listed = ", ".join(f"'{path}'" for path in missing)
        super().__init__(f"The train stage's inputs {listed} do not exist; build them first.")
        self.missing = missing


class DlkitOverridesError(ValueError):
    """``DLKIT_*`` environment variables are set, which dlkit would merge into every job.

    Attributes:
        variables: The set variables, sorted.
    """

    def __init__(self, variables: tuple[str, ...]) -> None:
        super().__init__(
            f"dlkit merges {', '.join(variables)} into every job it loads, so the job files "
            "would not be the whole input of training; unset them."
        )
        self.variables = variables


def train_inputs(
    unit: TrainUnit, config_dir: Path, settings: NeurallsSettings, checkout: Path
) -> TrainInputs:
    """What the train stage of ``unit`` reads besides the unit itself.

    Args:
        unit: A train unit.
        config_dir: Directory the unit's registry paths resolve relative to.
        settings: The roots its dataset config is loaded with.
        checkout: The checkout holding the shared tracking config.
    """
    binding = get_assignment_binding(unit.case, config_dir, unit.assignment)
    return TrainInputs(
        binding=binding,
        profiles=job_profile_files(binding.job_config_path),
        tracking_config=checkout.joinpath(*TRACKING_CONFIG.parts),
        dataset_dir=dataset_directory(binding.data_source, settings),
    )


def require_train_inputs(inputs: TrainInputs) -> None:
    """Fail unless every input of a train stage exists.

    Raises:
        MissingTrainInputsError: Naming every missing input.
    """
    missing = tuple(path for path in inputs.files if not path.exists())
    if missing:
        raise MissingTrainInputsError(missing)


def require_no_dlkit_overrides(environment: Mapping[str, str]) -> None:
    """Fail when ``environment`` sets a ``DLKIT_*`` variable.

    Raises:
        DlkitOverridesError: Naming every such variable.
    """
    variables = tuple(
        sorted(name for name in environment if name.startswith(DLKIT_VARIABLE_PREFIX))
    )
    if variables:
        raise DlkitOverridesError(variables)
