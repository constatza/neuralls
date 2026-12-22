"""``neuralls pipeline render``: render the checkout's configs and write or check the result.

The shell around `render_pipeline`: it finds the checkout, loads every case and family config
with sentinel roots (no profile, environment or data file is read), reads the package source
and ``uv.lock``, and hands the result to the workspace.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Final

from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.render import (
    PRODUCTION_LAUNCHER,
    LoadedCase,
    LoadedFamily,
    RenderedPipeline,
    render_pipeline,
)
from neuralls.composition.pipeline.runtime_versions import read_runtime_versions
from neuralls.composition.pipeline.workspace import (
    WorkspaceDiff,
    check_workspace,
    write_workspace,
)
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.checkout import CheckoutRoot, find_checkout_root
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import (
    load_symbolic_case_config,
    load_symbolic_data_config,
    load_symbolic_family_config,
)
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace

_CASES_DIR: Final = Path("configs", "cases")
_FAMILIES_DIR: Final = Path("configs", "families")
_CONFIG_GLOB: Final = "*.toml"
_PACKAGE_DIR: Final = Path("src", "neuralls")
_LOCK_FILE: Final = "uv.lock"
_PROBE: Final = "dvc.yaml"
"""A child of the working directory, so the checkout search starts at the directory itself."""


def _repo_path(path: Path, roots: SymbolicRoots) -> RepoPath:
    return RepoPath(PurePosixPath(path.relative_to(roots.repo_root).as_posix()))


def _load_case(path: Path, roots: SymbolicRoots) -> LoadedCase:
    case = load_symbolic_case_config(path, roots)
    return LoadedCase(
        _repo_path(path, roots),
        tuple(load_symbolic_data_config(entry.source, roots) for entry in case.datasets),
    )


def render_checkout(roots: SymbolicRoots) -> RenderedPipeline:
    """Render every ``configs/cases/**`` case and ``configs/families/*`` family of the checkout.

    Raises:
        ConfigOutsideRepositoryError: A config names one outside the checkout.
        Every error of `render_pipeline`.
    """
    root = roots.repo_root
    cases = tuple(
        _load_case(path, roots) for path in sorted((root / _CASES_DIR).rglob(_CONFIG_GLOB))
    )
    families = tuple(
        LoadedFamily(_repo_path(path, roots), load_symbolic_family_config(path, roots))
        for path in sorted((root / _FAMILIES_DIR).glob(_CONFIG_GLOB))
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
