"""Run one report unit: the ``report-*`` stage's work, a case config's report from its results."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.comparison_report import run_report_unit
from neuralls.composition.pipeline.report_inputs import ReportTarget
from neuralls.domain.pipeline.paths import repo_path
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings


def run_report_unit_file(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Write the report of the report unit at ``unit``; return its report directory.

    The unit's place, ``pipeline/units/report/<case>/<config>.toml``, names the result
    directories it reads, ``results/<case>/<config>/*``, and the report directory it writes,
    ``reports/<case>/<config>``, of the same checkout.

    Raises:
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        UnitPathError: ``unit`` is not at a report unit's place.
        Every error of `run_report_unit`.
    """
    checkout = find_checkout_root(unit)
    target = ReportTarget.of_unit(repo_path(unit.resolve(), checkout.path))
    case, config_dir = load_validated_case_config(unit, settings)
    return (run_report_unit(case, config_dir, settings, checkout=checkout, target=target),)
