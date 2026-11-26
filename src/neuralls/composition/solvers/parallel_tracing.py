"""Process-parallel block tracing: the independent CG systems of a block split across workers.

Generation's CG trajectories are short single-RHS torchalg solves whose cost is Python
dispatch, not arithmetic, so neither torch's intra-op threads nor threads in this process
speed them up (the GIL serialises the dispatch). Worker processes do. Every system is
solved by the same ``trace_pcg_block`` code a serial run uses, from the same inputs, so
the traces are identical bit for bit, whatever the worker count; they are returned in
row order.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Generator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from neuralls.composition.solvers.torchalg_runner import trace_pcg_block
from neuralls.domain.generation.interfaces import SolverTrace, TracingSolverCallable
from neuralls.shared.constants import SERIAL_GENERATION_WORKERS
from neuralls.shared.types import SystemMatrix

_WORKER_TORCH_THREADS: Final = 1
"""Each worker already fills a core; torch threads inside a worker only add contention.
A trace is bitwise independent of the thread count (row-wise CSR products, fixed-order
reductions), so this changes speed only."""

_PRELOAD: Final = ["neuralls.composition.solvers.torchalg_runner"]
"""Imported once by the fork server, so workers fork with torch and torchalg loaded."""


def _init_worker() -> None:
    torch.set_num_threads(_WORKER_TORCH_THREADS)


def _pool_context() -> multiprocessing.context.BaseContext:
    """The fork server where the platform has one (POSIX), else spawn (Windows).

    Plain ``fork`` is avoided: forking a process whose OpenMP pool is running can hang.
    """
    if "forkserver" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(_PRELOAD)
        return context
    return multiprocessing.get_context("spawn")


class ParallelTracingSolver:
    """Block tracing solver that splits each block into contiguous chunks, one per worker.

    The pool starts on the first block, so a run without CG strategies never pays for it.
    """

    def __init__(self, workers: int) -> None:
        if workers <= SERIAL_GENERATION_WORKERS:
            raise ValueError(f"a parallel tracing solver needs at least 2 workers, got {workers}")
        self._workers = workers
        self._pool: ProcessPoolExecutor | None = None

    def __call__(
        self,
        A: SystemMatrix,
        rhs: NDArray[np.float64],
        *,
        maxiter: int,
        rtol: float,
        atol: float,
    ) -> list[SolverTrace]:
        pool = self._started_pool()
        chunks = np.array_split(rhs, min(self._workers, len(rhs)))
        futures = [
            pool.submit(trace_pcg_block, A, chunk, maxiter=maxiter, rtol=rtol, atol=atol)
            for chunk in chunks
        ]
        return [trace for future in futures for trace in future.result()]

    def _started_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self._workers, mp_context=_pool_context(), initializer=_init_worker
            )
        return self._pool

    def close(self) -> None:
        """Shut the pool down, if it was started."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


@contextmanager
def tracing_solver(workers: int) -> Generator[TracingSolverCallable]:
    """The block tracing solver for ``workers`` processes, released on exit.

    Args:
        workers: Worker processes; ``1`` solves serially in this process.

    Yields:
        ``trace_pcg_block`` for one worker, else a ``ParallelTracingSolver``.
    """
    if workers == SERIAL_GENERATION_WORKERS:
        yield trace_pcg_block
        return
    solver = ParallelTracingSolver(workers)
    try:
        yield solver
    finally:
        solver.close()
