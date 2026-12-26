"""What a method's setup on one matrix is timed as: every call its timer covers, and nothing else.

A setup is timed twice, warm-memo then fresh-memo; `domain/solver/measurement-protocol.md` says
what each covers and which number is reported. What runs before a setup (checkpoint loading,
staging) and after it (solves, realized facts) is `comparison_run.py`'s and is not timed here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
from torchalg.preconditioners.base import Preconditioner
from torchalg.utils.weak_cache import fresh_memos

from neuralls.composition.comparison._preconditioner_setup import (
    PreconditionerService,
    _bind_extra_inputs,
    _schedule_preconditioner,
)
from neuralls.domain.solver.models.benchmark_events import SetupCompleted
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.shared.device import (
    FailedTimedRuns,
    RepeatAgreement,
    TimedRuns,
    TimingRepeatPolicy,
    WorkloadMemoryObserver,
    release_device_memory,
    repeat_timed_outcome,
)

MIN_WARM_MEMO_WARMUP = 1
"""Warm-memo timing needs one warm-up execution to fill the memos it then keeps."""


def _build_scheduled(
    service: PreconditionerService, matrix: torch.Tensor, cfg: PreconditionerConfig
) -> Preconditioner:
    """Construct, `.setup()` and schedule-wrap one preconditioner — the timed unit of a build."""
    return _schedule_preconditioner(cfg, matrix, service.create_preconditioner(matrix, cfg))


def _build_scheduled_and_bind(
    service: PreconditionerService,
    matrix: torch.Tensor,
    cfg: PreconditionerConfig,
    staged_inputs: tuple[np.ndarray, ...],
) -> Preconditioner:
    """Build one method and perform required conversion/binding in setup time."""
    scheduled = _build_scheduled(service, matrix, cfg)
    _bind_extra_inputs(scheduled, matrix, staged_inputs)
    return scheduled


def _build_with_fresh_memos(
    service: PreconditionerService,
    matrix: torch.Tensor,
    cfg: PreconditionerConfig,
    staged_inputs: tuple[np.ndarray, ...],
) -> Preconditioner:
    """Build one method with every torchalg memo cleared, so it pays its per-matrix memoized work.

    Timed repeats of one build share the matrix object, which keys torchalg's memos (the
    Jacobi damping estimate); without clearing, only the warm-up would pay for them.
    """
    with fresh_memos():
        return _build_scheduled_and_bind(service, matrix, cfg, staged_inputs)


@dataclass(frozen=True, slots=True)
class SetupTiming:
    """What a setup measured before it finished or failed (all zero when it failed untimed)."""

    seconds: float = 0.0
    samples_seconds: tuple[float, ...] = ()
    peak_memory_bytes: int = 0


@dataclass(frozen=True, slots=True)
class TimedSetup:
    """A setup that finished under both timings.

    Attributes:
        preconditioner: What the first timed fresh-memo execution built, which serves the solves.
        fresh: The fresh-memo timing, the setup's reported cost.
        warm: The warm-memo timing, as the completed outcome stores it.
        agreement: Whether the fresh-memo repeats built one operator.
    """

    preconditioner: Preconditioner
    fresh: SetupTiming
    warm: SetupCompleted
    agreement: RepeatAgreement


@dataclass(frozen=True, slots=True)
class FailedSetup:
    """A setup that raised under one of the timings, and what that timing measured before."""

    error: Exception
    timing: SetupTiming


def _measured(runs: TimedRuns[Preconditioner] | FailedTimedRuns) -> SetupTiming:
    return SetupTiming(runs.seconds, runs.samples_seconds, runs.peak_memory_bytes)


def time_setup(
    service: PreconditionerService,
    matrix: torch.Tensor,
    cfg: PreconditionerConfig,
    staged_inputs: tuple[np.ndarray, ...],
    policy: TimingRepeatPolicy,
    *,
    fingerprint: Callable[[Preconditioner], int | None],
    observer: WorkloadMemoryObserver,
) -> TimedSetup | FailedSetup:
    """Time one method's setup on ``matrix``, warm-memo then fresh-memo.

    Warm-memo timing first, so its build is released before the fresh build that feeds the
    solves exists; `fresh_memos()` clears the memos on entry, so the fresh timing does not
    depend on this order. Its warm-up is at least one execution: with none, the first warm
    sample would pay the memo miss and the median would no longer be the memoized-free time.
    Its agreement is unused: `repeat_timed_outcome` already logs a `Diverged` warning, and
    only the fresh agreement is stored.
    """
    warm = repeat_timed_outcome(
        lambda: _build_scheduled_and_bind(service, matrix, cfg, staged_inputs),
        replace(policy, warmup=max(MIN_WARM_MEMO_WARMUP, policy.warmup)),
        device=matrix.device,
        fingerprint=fingerprint,
    )
    observer.observe_operation(warm.peak_memory_bytes)
    if isinstance(warm, FailedTimedRuns):
        return FailedSetup(warm.error, _measured(warm))
    completed = SetupCompleted(memo_warm_s=warm.seconds, memo_warm_samples_s=warm.samples_seconds)
    del warm
    release_device_memory()
    fresh = repeat_timed_outcome(
        lambda: _build_with_fresh_memos(service, matrix, cfg, staged_inputs),
        policy,
        device=matrix.device,
        fingerprint=fingerprint,
    )
    observer.observe_operation(fresh.peak_memory_bytes)
    if isinstance(fresh, FailedTimedRuns):
        return FailedSetup(fresh.error, _measured(fresh))
    return TimedSetup(fresh.value, _measured(fresh), completed, fresh.agreement)
