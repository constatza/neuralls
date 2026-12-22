"""Run this process on a fixed number of threads, pinned to as many CPUs where the OS allows it.

A stage's timings are only comparable with others taken on the same thread count, so every
``neuralls stage`` applies its machine's count before it does any work. Pinning keeps the
threads on fixed CPUs, so the OS scheduler cannot spread them over more cores than the count
or migrate them between runs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Final

import psutil
import torch

PINNING_PLATFORMS: Final = frozenset({"linux", "win32"})
"""Where psutil sets a process's CPU affinity (``sched_setaffinity``, ``SetProcessAffinityMask``)."""


@dataclass(frozen=True, slots=True)
class Pinned:
    """The process runs only on ``cpus``."""

    cpus: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Unpinned:
    """The OS offers no affinity call (macOS); only the thread count is set."""


type ThreadPlacement = Pinned | Unpinned


def apply_threads(threads: int) -> ThreadPlacement:
    """Set torch's intra-op thread count to ``threads`` and pin the process to that many CPUs.

    The CPUs are the first ``threads`` the process may already run on, so a launcher's own
    affinity (a job scheduler's CPU set) is narrowed, never widened.
    """
    torch.set_num_threads(threads)
    if sys.platform not in PINNING_PLATFORMS:
        return Unpinned()
    process = psutil.Process()
    cpus = tuple(sorted(process.cpu_affinity())[:threads])
    process.cpu_affinity(list(cpus))
    return Pinned(cpus)
