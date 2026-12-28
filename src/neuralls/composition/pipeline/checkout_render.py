"""``neuralls pipeline render``: render the checkout's configs and write or check the result.

The shell around `render_pipeline`: it finds the checkout, loads every case and family config
with sentinel roots (no profile, environment or data file is read), reads the package source
and ``uv.lock``, and hands the result to the workspace.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout, LoadedFamily, LoadedJob
from neuralls.composition.pipeline.render import (
    PRODUCTION_LAUNCHER,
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
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.dlkit_bridge import require_no_dlkit_overrides
from neuralls.platform.config.job_unit import read_merged_job
from neuralls.platform.config.loaders.symbolic import (
    load_symbolic_case_file,
    load_symbolic_data_config,
    load_symbolic_family_config,
    symbolic_config_sets,
)
from neuralls.platform.config.models.dataset_source import source_file
from neuralls.platform.config.registry import resolve_job_config_path
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace

_CASES_DIR: Final = Path("configs", "cases")
_FAMILIES_DIR: Final = Path("configs", "families")
_INGREDIENT_DIRS: Final = (
    Path("configs", "datasets"),
    Path("configs", "jobs"),
    Path("configs", "method_sets"),
    Path("configs", "profiles"),
    Path("configs", "rhs"),
)
"""Where the configs a case names live; each one must be named by some case."""
_CONFIG_GLOB: Final = "*.toml"
_PACKAGE_DIR: Final = Path("src", "neuralls")
_LOCK_FILE: Final = "uv.lock"
_PROBE: Final = "uv.lock"
"""A child of the working directory, so the checkout search starts at the directory itself."""


def load_case(path: Path, roots: SymbolicRoots) -> LoadedCase:
    """Load the case config at ``path`` and the dataset and job configs it names, with ``roots``.

    Args:
        path: The case config, absolute and inside ``roots.repo_root``.
        roots: The sentinel roots.

    Raises:
        ConfigOutsideRepositoryError: The case names a config outside the checkout.
        Every error of `read_merged_job`.
    """
    file = load_symbolic_case_file(path, roots)
    case = file.case
    jobs = tuple(
        (entry.id, read_merged_job(resolve_job_config_path(case, path.parent, entry.id), roots))
        for entry in case.jobs
    )
    configs = (
        *symbolic_config_sets(path, roots),
        *(source_file(entry.source) for entry in case.datasets),
        *(file for _, job in jobs for file in job.files),
    )
    return LoadedCase(
        path=repo_path(path, roots.repo_root),
        file=file,
        datasets=tuple(load_symbolic_data_config(entry.source, roots) for entry in case.datasets),
        jobs=tuple(LoadedJob(job_id, job.document) for job_id, job in jobs),
        configs=tuple(
            repo_path(file.resolve(), roots.repo_root) for file in dict.fromkeys(configs)
        ),
    )


def render_checkout(roots: SymbolicRoots) -> RenderedPipeline:
    """Render every ``configs/cases/**`` case and ``configs/families/**`` family of the checkout.

    Raises:
        DlkitOverridesError: A dlkit job patch variable (``DLKIT_<SECTION>__<key>``) is set, which dlkit would merge
            into every train stage's job unseen by its deps.
        OrphanConfigError: A set, job, profile or dataset config under ``configs/`` that no case
            names.
        Every error of `load_case`, `LoadedCheckout.of` and `render_pipeline`.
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
        LoadedCheckout.of(cases, families, roots),
        read_source_tree(root / _PACKAGE_DIR),
        read_runtime_versions(root / _LOCK_FILE),
        PRODUCTION_LAUNCHER,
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
