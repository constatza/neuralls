"""Run one report unit: the ``report-*`` stage's work, a case config's report from its results."""

from __future__ import annotations

import os
from pathlib import Path

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.comparison_report import run_report_unit
from neuralls.composition.assignments.report_inputs import ReportTarget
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


def report_unit_path(target: ReportTarget) -> RepoPath:
    """The report stage's unit file, ``pipeline/units/report/<case>/<config>.toml``."""
    return unit_path(UnitKind.REPORT, str(target.key))


def report_target_of_unit(path: RepoPath) -> ReportTarget:
    """The report whose unit is ``path``.

    Raises:
        UnitPathError: ``path`` is not ``pipeline/units/report/<case>/<config>.toml``.
    """
    kind_dir = UNITS_DIR.path / UnitKind.REPORT.value
    if not path.path.is_relative_to(kind_dir) or path.path.suffix != TOML_SUFFIX:
        raise UnitPathError(path, UnitPathRejection.NOT_A_REPORT_UNIT)
    match path.path.relative_to(kind_dir).parts:
        case (case, _):
            return ReportTarget(CaseConfigKey(case, path.path.stem))
        case _:
            raise UnitPathError(path, UnitPathRejection.NOT_A_REPORT_UNIT)


def run_report_unit_file(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Write the report of the report unit at ``unit``; return its report directory.

    The unit's place, ``pipeline/units/report/<case>/<config>.toml``, names the result
    directories it reads, ``results/<case>/<config>/*``, and the report directory it writes,
    ``reports/<case>/<config>``, of the same checkout.

    Raises:
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        UnitPathError: ``unit`` is not at a report unit's place.
        DlkitOverridesError: A dlkit job patch variable (``DLKIT_<SECTION>__<key>``) is set, which dlkit would
            merge into the jobs the methods are named from.
        Every error of `run_report_unit`.
    """
    require_no_dlkit_overrides(os.environ)
    checkout = find_checkout_root(unit)
    target = report_target_of_unit(repo_path(unit.resolve(), checkout.path))
    case, config_dir = load_validated_case_config(unit, settings)
    return (run_report_unit(case, config_dir, settings, checkout=checkout, target=target),)
