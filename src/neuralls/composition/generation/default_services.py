"""Default collaborators for generation workflows."""

from __future__ import annotations

from neuralls.composition.generation.ports import SplitStore
from neuralls.composition.solvers import solve_pcg_block
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable
from neuralls.domain.generation.ports import ArchiveSource
from neuralls.platform.storage.archive_source import FsArchiveSource
from neuralls.platform.storage.split_store import FsSplitStore

FS_SPLIT_STORE: SplitStore = FsSplitStore()
"""The split store every production workflow shares: the split file inside the dataset directory."""

FS_ARCHIVE_SOURCE: ArchiveSource = FsArchiveSource()
"""The archive source every production workflow shares: the local filesystem."""


def make_solver() -> FinalIterateSolverCallable:
    """The default final-iterate CG solver of the ``residuals``/``cg_errors`` strategies.

    It runs torchalg PCG in this process, one batched solve per block of right-hand sides,
    keeping only the final iterate (``composition/solvers/README.md`` gives the measurements).
    """
    return solve_pcg_block
