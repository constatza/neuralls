"""Default collaborators for generation workflows."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.generation.ports import GenerationTimingStore, SplitStore
from neuralls.composition.solvers import solve_pcg_block
from neuralls.domain.generation.interfaces import FinalIterateSolverCallable
from neuralls.domain.generation.ports import ArchiveSource
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.storage.archive_source import FsArchiveSource
from neuralls.platform.storage.generation_timing import FsGenerationTimingStore
from neuralls.platform.storage.split_store import FsSplitStore

FS_SPLIT_STORE: SplitStore = FsSplitStore()
"""The split store every production workflow shares: the split file inside the dataset directory."""

FS_ARCHIVE_SOURCE: ArchiveSource = FsArchiveSource()
"""The archive source every production workflow shares: the local filesystem."""


def generation_timings_for(config_path: Path) -> GenerationTimingStore:
    """The timing store in the workspace of the git checkout holding ``config_path``.

    Raises:
        CheckoutNotFoundError: When no ancestor of ``config_path`` is a checkout root.
    """
    return FsGenerationTimingStore(find_checkout_root(config_path))


def make_solver() -> FinalIterateSolverCallable:
    """The default final-iterate CG solver of the ``residuals``/``cg_errors`` strategies.

    It runs torchalg PCG in this process, one batched solve per block of right-hand sides,
    keeping only the final iterate (``composition/solvers/README.md`` gives the measurements).
    """
    return solve_pcg_block
