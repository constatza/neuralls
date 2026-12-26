"""The work of a report stage: read the unit, write the experiment's report from its results."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.assignments.comparison_report import run_report_unit
from neuralls.composition.assignments.report_inputs import ReportTarget
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit, require_experiment_unit


def run(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Write the report of the experiment the unit at ``unit`` names; return its directory.

    Raises:
        InvalidUnitError: ``unit`` is no unit of a whole experiment.
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        Every error of `run_report_unit`.
    """
    file = read_unit(unit)
    scope = require_experiment_unit(unit, file)
    case = parse_case_config(dict(file.config), ConfigContext.for_file(unit, settings))
    report = run_report_unit(
        case,
        unit.resolve().parent,
        settings,
        checkout=find_checkout_root(unit),
        target=ReportTarget(scope.key),
    )
    return (report,)
