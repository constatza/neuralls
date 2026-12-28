"""The work of a scaling stage: read the unit, write the analysis from its points' reports."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.assignments.scaling_inputs import ScalingTarget
from neuralls.composition.assignments.scaling_report import run_scaling_unit
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case_file import parse_case_file
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit, require_subject_unit
from neuralls.shared.types import AnalysisId


def run(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Write the scaling analysis the unit at ``unit`` names; return its directory.

    Raises:
        InvalidUnitError: ``unit`` is no unit of one analysis of an experiment.
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        Every error of `run_scaling_unit`.
    """
    file = read_unit(unit)
    scope = require_subject_unit(unit, file)
    case = parse_case_file(dict(file.config), ConfigContext.for_file(unit, settings))
    directory = run_scaling_unit(
        case,
        checkout=find_checkout_root(unit),
        target=ScalingTarget(scope.key, AnalysisId(scope.subject)),
    )
    return (directory,)
