"""Default collaborators for generation workflows."""

from __future__ import annotations

from neuralls.composition.generation.ports import SplitStore
from neuralls.composition.solvers import trace_pcg_block
from neuralls.domain.generation.interfaces import TracingSolverCallable
from neuralls.domain.generation.ports import ArchiveSource
from neuralls.platform.storage.archive_source import FsArchiveSource
from neuralls.platform.storage.split_store import FsSplitStore

FS_SPLIT_STORE: SplitStore = FsSplitStore()
"""The split store every production workflow shares: the split file inside the dataset directory."""

FS_ARCHIVE_SOURCE: ArchiveSource = FsArchiveSource()
"""The archive source every production workflow shares: the local filesystem."""


def make_solver() -> TracingSolverCallable:
    """The default tracing solver of the ``residuals``/``cg_errors`` strategies.

    It traces torchalg PCG with full iteration history in this process, one batched solve
    per block of right-hand sides (``composition/solvers/README.md`` gives the measurements).
    """
    return trace_pcg_block
