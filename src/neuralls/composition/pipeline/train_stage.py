"""Run one train unit: the ``train-*`` stage's work, one assignment into its checkpoint and record."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, assert_never

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.train_units import TrainUnit
from neuralls.composition.assignments.training_batch import (
    Trained,
    TrainingFailed,
    TrainingFailedError,
    train_unit,
)
from neuralls.composition.pipeline.layout import (
    TOML_SUFFIX,
    UNITS_DIR,
    UnitKind,
    UnitPathError,
    UnitPathRejection,
    unit_path,
)
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath, repo_path
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.trained_model import (
    TrainedModels,
    checkpoint_location,
    fit_record_location,
)
from neuralls.shared.types import AssignmentId

TRAIN_STAGE_PREFIX: Final = "train"
"""First word of every train stage's name: ``train-<case>-<config>-<assignment>``."""


@dataclass(frozen=True, slots=True)
class TrainTarget:
    """One train stage: an assignment of one case config.

    It names the stage's unit, ``pipeline/units/train/<case>/<config>/<assignment>.toml``, and
    its two outs, so the stage finds where to write from where its unit lies.

    Attributes:
        key: The case config.
        assignment: The assignment trained.
    """

    key: CaseConfigKey
    assignment: AssignmentId

    @property
    def unit(self) -> RepoPath:
        """The stage's unit file."""
        return unit_path(UnitKind.TRAIN, f"{self.key}/{self.assignment}")

    @property
    def stage(self) -> StageName:
        """The stage's name."""
        return StageName.sanitize(
            f"{TRAIN_STAGE_PREFIX}-{self.key.case}-{self.key.config}-{self.assignment}"
        )

    @property
    def checkpoint(self) -> RootedPath:
        """The trained checkpoint, under the output data root (`checkpoint_location`)."""
        return RootedPath(DataRoot.OUTPUT, checkpoint_location(self.key, self.assignment))

    @property
    def fit_record(self) -> RepoPath:
        """The fit record, in the checkout (`fit_record_location`)."""
        return RepoPath(fit_record_location(self.key, self.assignment))

    @classmethod
    def of_unit(cls, path: RepoPath) -> TrainTarget:
        """The target whose unit is ``path``.

        Raises:
            UnitPathError: ``path`` is not ``pipeline/units/train/<case>/<config>/<assignment>.toml``.
        """
        kind_dir = UNITS_DIR.path / UnitKind.TRAIN.value
        if not path.path.is_relative_to(kind_dir) or path.path.suffix != TOML_SUFFIX:
            raise UnitPathError(path, UnitPathRejection.NOT_A_TRAIN_UNIT)
        match path.path.relative_to(kind_dir).parts:
            case (case, config, _):
                return cls(CaseConfigKey(case, config), AssignmentId(path.path.stem))
            case _:
                raise UnitPathError(path, UnitPathRejection.NOT_A_TRAIN_UNIT)


def run_train_unit_file(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Train the assignment of the train unit at ``unit``; return its checkpoint and record.

    The unit's place, ``pipeline/units/train/<case>/<config>/<assignment>.toml``, names the
    assignment and where its checkpoint and fit record go.

    Raises:
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        UnitPathError: ``unit`` is not at a train unit's place.
        TrainingFailedError: The assignment's training or its finalization failed.
        Every error of `train_unit`.
    """
    checkout = find_checkout_root(unit)
    target = TrainTarget.of_unit(repo_path(unit.resolve(), checkout.path))
    case, _ = load_validated_case_config(unit, settings)
    models = TrainedModels(target.key, settings.output_dir, checkout.path)
    outcome = train_unit(TrainUnit(target.assignment, case), unit, settings, models)
    match outcome:
        case Trained(files=files):
            return (files.checkpoint, files.fit_record)
        case TrainingFailed(assignment=assignment, error=error):
            raise TrainingFailedError(assignment, error)
        case unreachable:
            assert_never(unreachable)
