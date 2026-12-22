"""Run one compare unit: the ``compare-*`` stage's work, one method into its result directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.compare_inputs import compare_inputs, require_compare_inputs
from neuralls.composition.assignments.comparison_batch import run_compare_unit
from neuralls.composition.pipeline.layout import (
    TOML_SUFFIX,
    UNITS_DIR,
    UnitKind,
    UnitPathError,
    UnitPathRejection,
    unit_path,
)
from neuralls.domain.pipeline.paths import RepoPath, repo_path
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.dlkit_bridge import require_no_dlkit_overrides
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.result_directory import result_location
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import PreconditionerName


@dataclass(frozen=True, slots=True)
class CompareTarget:
    """One compare stage: a method of one case config.

    It names the stage's unit, ``pipeline/units/compare/<case>/<config>/<method>.toml``, and
    its result directory, ``results/<case>/<config>/<method>``, so the stage finds where to
    write from where its unit lies.

    Attributes:
        key: The case config.
        method: The method's result identifier.
    """

    key: CaseConfigKey
    method: PreconditionerName

    @property
    def unit(self) -> RepoPath:
        """The stage's unit file."""
        return unit_path(UnitKind.COMPARE, f"{self.key}/{self.method}")

    @property
    def result(self) -> RepoPath:
        """The method's result directory, the stage's one out."""
        return RepoPath(result_location(self.key, self.method))

    @classmethod
    def of_unit(cls, path: RepoPath) -> CompareTarget:
        """The target whose unit is ``path``.

        Raises:
            UnitPathError: ``path`` is not ``pipeline/units/compare/<case>/<config>/<method>.toml``.
        """
        kind_dir = UNITS_DIR.path / UnitKind.COMPARE.value
        if not path.path.is_relative_to(kind_dir) or path.path.suffix != TOML_SUFFIX:
            raise UnitPathError(path, UnitPathRejection.NOT_A_COMPARE_UNIT)
        match path.path.relative_to(kind_dir).parts:
            case (case, config, _):
                return cls(CaseConfigKey(case, config), PreconditionerName(path.path.stem))
            case _:
                raise UnitPathError(path, UnitPathRejection.NOT_A_COMPARE_UNIT)


def run_compare_unit_file(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Run the method of the compare unit at ``unit``; return its result directory.

    The unit's place, ``pipeline/units/compare/<case>/<config>/<method>.toml``, names the
    result directory, ``results/<case>/<config>/<method>`` of the same checkout, and the case
    config whose trained models the method loads. The method's
    own failure is its ``[failed]`` outcome, not an error.

    Raises:
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        UnitPathError: ``unit`` is not at a compare unit's place.
        DlkitOverridesError: A dlkit job patch variable (``DLKIT_<SECTION>__<key>``) is set, which dlkit would
            merge into the jobs the method is named or built from.
        MissingCompareInputsError: An input the unit reads does not exist.
        Every error of `run_compare_unit`.
    """
    require_no_dlkit_overrides(os.environ)
    checkout = find_checkout_root(unit)
    target = CompareTarget.of_unit(repo_path(unit.resolve(), checkout.path))
    case, config_dir = load_validated_case_config(unit, settings)
    models = TrainedModels(target.key, settings.output_dir, checkout.path)
    require_compare_inputs(compare_inputs(case, config_dir, settings, models))
    result_dir = checkout.path.joinpath(*target.result.path.parts)
    run_compare_unit(case, unit, settings, models=models, result_dir=result_dir)
    return (result_dir,)
