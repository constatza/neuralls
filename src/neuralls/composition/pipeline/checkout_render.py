"""``neuralls pipeline render``: render the checkout's configs and write or check the result.

The shell around `render_pipeline`: it finds the checkout, loads every case and family config
with sentinel roots (no profile, environment or data file is read), reads the package source
and ``uv.lock``, and hands the result to the workspace.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from neuralls.composition.assignments.compare_inputs import compare_inputs, unit_configs
from neuralls.composition.assignments.compare_units import compare_units
from neuralls.composition.assignments.report_inputs import ReportTarget, report_inputs
from neuralls.composition.assignments.train_inputs import (
    train_inputs,
)
from neuralls.composition.assignments.train_units import train_units
from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.render import (
    PRODUCTION_LAUNCHER,
    LoadedCase,
    LoadedCompareUnit,
    LoadedComparison,
    LoadedFamily,
    LoadedReport,
    LoadedTrainUnit,
    NoComparison,
    RenderedPipeline,
    render_pipeline,
    require_no_orphan_configs,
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
from neuralls.platform.config.dlkit_bridge import require_no_dlkit_overrides
from neuralls.platform.config.loaders import (
    load_symbolic_case_config,
    load_symbolic_data_config,
    load_symbolic_family_config,
)
from neuralls.platform.config.units import report_unit
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace
from neuralls.platform.storage.trained_model import TrainedModels

_CASES_DIR: Final = Path("configs", "cases")
_FAMILIES_DIR: Final = Path("configs", "families")
_INGREDIENT_DIRS: Final = (
    Path("configs", "datasets"),
    Path("configs", "jobs"),
    Path("configs", "profiles"),
)
"""Where the configs a case names live; each one must be named by some case."""
_CONFIG_GLOB: Final = "*.toml"
_PACKAGE_DIR: Final = Path("src", "neuralls")
_LOCK_FILE: Final = "uv.lock"
_PROBE: Final = "dvc.yaml"
"""A child of the working directory, so the checkout search starts at the directory itself."""


def load_case(path: Path, roots: SymbolicRoots) -> LoadedCase:
    """Load the case config at ``path``: its datasets, train, compare and report units, with ``roots``.

    A case that plans no system (only trains) has no compare or report unit.

    Args:
        path: The case config, absolute and inside ``roots.repo_root``.
        roots: The sentinel roots.

    Raises:
        ConfigOutsideRepositoryError: The case names a config outside the checkout.
        DuplicateMethodNameError: Two compare methods share a result identifier.
    """
    case = load_symbolic_case_config(path, roots)
    config_dir = path.parent
    location = repo_path(path, roots.repo_root)
    configs = tuple(repo_path(named, roots.repo_root) for named in unit_configs(case, config_dir))
    datasets = tuple(load_symbolic_data_config(entry.source, roots) for entry in case.datasets)
    train = tuple(
        LoadedTrainUnit(unit, train_inputs(unit, config_dir, roots.settings, roots.repo_root))
        for unit in train_units(case, config_dir, roots.settings)
    )
    if not case.comparisons and not case.comparison_sweeps:
        return LoadedCase(location, datasets, NoComparison(), train, configs)
    report = report_unit(case)
    key = CaseConfigKey.of(path)
    models = TrainedModels(key, roots.settings.output_dir, roots.repo_root)
    comparison = LoadedComparison(
        tuple(
            LoadedCompareUnit(unit, compare_inputs(unit.case, config_dir, roots.settings, models))
            for unit in compare_units(case, config_dir, roots.settings)
        ),
        LoadedReport(
            report,
            report_inputs(
                report,
                config_dir,
                roots.settings,
                checkout=roots.repo_root,
                target=ReportTarget(key),
            ),
        ),
    )
    return LoadedCase(location, datasets, comparison, train, configs)


def render_checkout(roots: SymbolicRoots) -> RenderedPipeline:
    """Render every ``configs/cases/**`` case and ``configs/families/**`` family of the checkout.

    Raises:
        DlkitOverridesError: A dlkit job patch variable (``DLKIT_<SECTION>__<key>``) is set, which dlkit would merge
            into every train stage's job unseen by its deps.
        OrphanConfigError: A job, profile or dataset config under ``configs/`` that no case
            names.
        Every error of `load_case` and of `render_pipeline`.
    """
    require_no_dlkit_overrides(os.environ)
    root = roots.repo_root
    cases = tuple(
        load_case(path, roots) for path in sorted((root / _CASES_DIR).rglob(_CONFIG_GLOB))
    )
    require_no_orphan_configs(
        (
            repo_path(path, root)
            for directory in _INGREDIENT_DIRS
            for path in (root / directory).rglob(_CONFIG_GLOB)
        ),
        cases,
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
