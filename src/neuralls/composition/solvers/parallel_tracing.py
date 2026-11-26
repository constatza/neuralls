"""Process-parallel block tracing: the independent CG systems of a block split across workers.

Each worker traces its contiguous chunk with the same ``trace_pcg_block`` a serial run
uses, one batched torchalg solve per chunk, and the traces are returned in row order.
A chunk is a narrower block than the whole, and the batched column dots and block product
may sum in another order at another width, so the traces equal the serial ones to
rounding, not bit for bit.

A batched solve issues the same few torch calls per step whatever its width, so Python
dispatch no longer dominates and splitting a block buys only the arithmetic spread over
cores, which torch's intra-op threads already give one in-process solve. Each worker also
receives the pickled matrix and returns its full histories through a pipe. On the 6-core
reference machine (27-point stencil, n=2940, 10 CG steps, 129 systems) the six-worker pool
took 93 ms per block against 33 ms for one in-process batched solve with six torch threads.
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

MIN_PARALLEL_ROWS: Final = 10
"""Fewest systems in a block sent to the pool; a smaller block is solved in this process.
Sending a block costs a fixed few milliseconds whatever its chunk count: the matrix is
pickled to the workers, and each one converts and validates it again before solving. On
the 6-core reference machine (27-point stencil, n=2940, 10 CG steps) a block of 12 systems
took 2.7 ms in process against 9.1 ms in the pool."""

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


def block_chunks(rows: int, workers: int) -> int:
    """Contiguous chunks a block of ``rows`` systems splits into.

    One, solved in this process, below ``MIN_PARALLEL_ROWS``; else one per worker, never
    more than one per system.
    """
    if rows < MIN_PARALLEL_ROWS:
        return 1
    return min(workers, rows)


class ParallelTracingSolver:
    """Block tracing solver that splits each block into contiguous chunks, at most one per worker.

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
        iterations: int,
    ) -> list[SolverTrace]:
        chunks = block_chunks(len(rhs), self._workers)
        if chunks == 1:
            return trace_pcg_block(A, rhs, iterations=iterations)
        pool = self._started_pool()
        futures = [
            pool.submit(trace_pcg_block, A, chunk, iterations=iterations)
            for chunk in np.array_split(rhs, chunks)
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
