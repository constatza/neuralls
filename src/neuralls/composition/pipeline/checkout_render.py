"""``neuralls pipeline render``: render the checkout's configs and write or check the result.

The shell around `render_pipeline`: it finds the checkout, loads every case and family config
with sentinel roots (no profile, environment or data file is read), reads the package source
and ``uv.lock``, and hands the result to the workspace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from neuralls.composition.assignments.compare_inputs import compare_inputs
from neuralls.composition.assignments.compare_units import compare_units
from neuralls.composition.assignments.report_inputs import ReportTarget, report_inputs
from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.render import (
    PRODUCTION_LAUNCHER,
    LoadedCase,
    LoadedCompareUnit,
    LoadedComparison,
    LoadedFamily,
    LoadedReport,
    NoComparison,
    RenderedPipeline,
    render_pipeline,
)
from neuralls.composition.pipeline.runtime_versions import read_runtime_versions
from neuralls.composition.pipeline.workspace import (
    WorkspaceDiff,
    check_workspace,
    write_workspace,
)
from neuralls.domain.pipeline.paths import repo_path
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import (
    load_symbolic_case_config,
    load_symbolic_data_config,
    load_symbolic_family_config,
)
from neuralls.platform.config.units import report_unit
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace

_CASES_DIR: Final = Path("configs", "cases")
_FAMILIES_DIR: Final = Path("configs", "families")
_CONFIG_GLOB: Final = "*.toml"
_PACKAGE_DIR: Final = Path("src", "neuralls")
_LOCK_FILE: Final = "uv.lock"
_PROBE: Final = "dvc.yaml"
"""A child of the working directory, so the checkout search starts at the directory itself."""


def load_case(path: Path, roots: SymbolicRoots) -> LoadedCase:
    """Load the case config at ``path``, its datasets, compare units and report unit with ``roots``.

    A case that plans no system (only trains) has no compare or report unit.

    Args:
        path: The case config, absolute and inside ``roots.repo_root``.
        roots: The sentinel roots.

    Raises:
        ConfigOutsideRepositoryError: The case names a config outside the checkout.
        CheckpointMethodError: A compare method loads a trained checkpoint.
        DuplicateMethodNameError: Two compare methods share a result identifier.
    """
    case = load_symbolic_case_config(path, roots)
    config_dir = path.parent
    location = repo_path(path, roots.repo_root)
    datasets = tuple(load_symbolic_data_config(entry.source, roots) for entry in case.datasets)
    if not case.comparisons and not case.comparison_sweeps:
        return LoadedCase(location, datasets, NoComparison())
    report = report_unit(case)
    comparison = LoadedComparison(
        tuple(
            LoadedCompareUnit(unit, compare_inputs(unit.case, config_dir, roots.settings))
            for unit in compare_units(case, config_dir, roots.settings)
        ),
        LoadedReport(
            report,
            report_inputs(
                report,
                config_dir,
                roots.settings,
                checkout=roots.repo_root,
                target=ReportTarget(CaseConfigKey.of(path)),
            ),
        ),
    )
    return LoadedCase(location, datasets, comparison)


def render_checkout(roots: SymbolicRoots) -> RenderedPipeline:
    """Render every ``configs/cases/**`` case and ``configs/families/**`` family of the checkout.

    Raises:
        Every error of `load_case` and of `render_pipeline`.
    """
    root = roots.repo_root
    cases = tuple(
        load_case(path, roots) for path in sorted((root / _CASES_DIR).rglob(_CONFIG_GLOB))
    )
    families = tuple(
        LoadedFamily(repo_path(path, roots.repo_root), load_symbolic_family_config(path, roots))
        for path in sorted((root / _FAMILIES_DIR).rglob(_CONFIG_GLOB))
    )
    return render_pipeline(
        cases,
        families,
        read_source_tree(root / _PACKAGE_DIR),
        read_runtime_versions(root / _LOCK_FILE),
        PRODUCTION_LAUNCHER,
        roots,
    )


def working_checkout_root(working_dir: Path) -> CheckoutRoot:
    """The checkout holding ``working_dir``, which may be the checkout root itself.

    Raises:
        CheckoutNotFoundError: ``working_dir`` is in no git checkout.
    """
    return find_checkout_root(working_dir / _PROBE)


def _working_checkout(working_dir: Path) -> tuple[RenderedPipeline, FsPipelineWorkspace]:
    roots = SymbolicRoots.for_checkout(working_checkout_root(working_dir).path)
    return render_checkout(roots), FsPipelineWorkspace(roots.repo_root)


def write_rendered_checkout(working_dir: Path) -> WorkspaceDiff:
    """Render the checkout holding ``working_dir`` and write it; return what changed.

    Raises:
        CheckoutNotFoundError: ``working_dir`` is in no git checkout.
    """
    return write_workspace(*_working_checkout(working_dir))


def check_rendered_checkout(working_dir: Path) -> WorkspaceDiff:
    """How the checkout holding ``working_dir`` differs from a fresh render; writes nothing.

    Raises:
        CheckoutNotFoundError: ``working_dir`` is in no git checkout.
    """
    return check_workspace(*_working_checkout(working_dir))
