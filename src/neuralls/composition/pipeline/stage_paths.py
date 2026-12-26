"""How a stage names a path of a symbolically loaded config.

A path is mapped once, by `pipeline_path`: under a sentinel root it becomes a `RootedPath`, in
the checkout a `RepoPath`, and anything else (a home directory, one machine's own directory) is
a render error, since another machine could not read it.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import assert_never

from neuralls.composition.pipeline.layout import data_root
from neuralls.domain.pipeline.paths import RepoPath, RootedPath, posix_below, repo_path
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.unit_writer import UnitLocation


class StrayPathError(ValueError):
    """A stage path under no data root and outside the checkout: only one machine has it.

    Attributes:
        stage: The stage naming it.
        path: The absolute path.
    """

    def __init__(self, stage: StageName, path: Path) -> None:
        super().__init__(
            f"Stage {stage.value!r} names '{path}', which is under no data root and outside "
            "the repository."
        )
        self.stage = stage
        self.path = path


class OutOutsideDataRootsError(ValueError):
    """A data out in the checkout: data outs live under a data root, never in git.

    Attributes:
        stage: The stage writing it.
        path: The out, relative to the checkout.
    """

    def __init__(self, stage: StageName, path: RepoPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} writes '{path.render()}' inside the repository; set it "
            "under a ${NEURALLS_*} data root."
        )
        self.stage = stage
        self.path = path


def pipeline_path(path: Path, roots: SymbolicRoots, stage: StageName) -> RepoPath | RootedPath:
    """How ``stage`` names the symbolically loaded absolute ``path`` in the pipeline.

    Raises:
        StrayPathError: ``path`` is under no sentinel and outside the checkout.
    """
    variable = roots.data_root_of(path)
    if variable is not None:
        return RootedPath(data_root(variable), posix_below(path, roots.sentinels[variable]))
    if path.is_relative_to(roots.repo_root):
        return repo_path(path, roots.repo_root)
    raise StrayPathError(stage, path)


def data_out_path(path: Path, roots: SymbolicRoots, stage: StageName) -> RootedPath:
    """``path`` as a data out: under a data root."""
    match pipeline_path(path, roots, stage):
        case RootedPath() as rooted:
            return rooted
        case RepoPath() as repo:
            raise OutOutsideDataRootsError(stage, repo)
        case unreachable:
            assert_never(unreachable)


def pipeline_paths(
    paths: Iterable[Path], roots: SymbolicRoots, stage: StageName
) -> tuple[RepoPath | RootedPath, ...]:
    """`pipeline_path` of each of ``paths``."""
    return tuple(pipeline_path(path, roots, stage) for path in paths)


def unit_location(unit: RepoPath, roots: SymbolicRoots) -> UnitLocation:
    """Where the unit file ``unit`` is written, whose relative paths start at its directory."""
    return UnitLocation(roots.repo_root.joinpath(*unit.path.parts), roots)
