"""Run this process on a fixed number of threads, pinned to as many CPUs where the OS allows it.

A stage's timings are only comparable with others taken on the same thread count, so every
``neuralls stage`` applies its machine's count before it does any work. Pinning keeps the
threads on fixed CPUs, so the OS scheduler cannot spread them over more cores than the count
or migrate them between runs. Torch's intra-op pool is not the only one: numpy and scipy run
their BLAS and OpenMP pools at the machine's core count unless capped, so every native pool
is limited to the same count.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Final

import psutil
import torch
from threadpoolctl import threadpool_limits

PINNING_PLATFORMS: Final = frozenset({"linux", "win32"})
"""Where psutil sets a process's CPU affinity (``sched_setaffinity``, ``SetProcessAffinityMask``)."""


class InsufficientCpusError(ValueError):
    """The process may run on fewer CPUs than the machine's thread count.

    Pinning to fewer CPUs than threads would oversubscribe them, so the stage's timings
    would not be the thread count's.

    Attributes:
        threads: The machine's thread count.
        available: The CPUs the process may run on.
    """

    def __init__(self, threads: int, available: int) -> None:
        super().__init__(
            f"The stage runs on {threads} threads, but this process may run on only "
            f"{available} CPUs; lower the thread count with `neuralls pipeline machine "
            "--threads` or widen the process's CPU set."
        )
        self.threads = threads
        self.available = available


@dataclass(frozen=True, slots=True)
class Pinned:
    """The process runs only on ``cpus``."""

    cpus: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Unpinned:
    """The OS offers no affinity call (macOS); only the thread count is set."""


type ThreadPlacement = Pinned | Unpinned


def apply_threads(threads: int) -> ThreadPlacement:
    """Run torch and every BLAS/OpenMP pool on ``threads`` threads, pinned to that many CPUs.

    The CPUs are the first ``threads`` the process may already run on, so a launcher's own
    affinity (a job scheduler's CPU set) is narrowed, never widened. The pool limits hold for
    the rest of the process, which runs one stage.

    Raises:
        InsufficientCpusError: The process may run on fewer than ``threads`` CPUs.
    """
    if sys.platform not in PINNING_PLATFORMS:
        _limit_pools(threads)
        return Unpinned()
    process = psutil.Process()
    allowed = sorted(process.cpu_affinity())
    if len(allowed) < threads:
        raise InsufficientCpusError(threads, len(allowed))
    _limit_pools(threads)
    cpus = tuple(allowed[:threads])
    process.cpu_affinity(list(cpus))
    return Pinned(cpus)


def _limit_pools(threads: int) -> None:
    """Cap torch's intra-op pool and every BLAS/OpenMP pool loaded so far at ``threads``."""
    torch.set_num_threads(threads)
    threadpool_limits(threads)
