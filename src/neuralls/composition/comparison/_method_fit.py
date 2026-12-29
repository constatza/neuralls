"""The one-off fit a method runs inside the comparison, before its per-matrix timed setups.

A POD method's basis and a learned local prolongator's candidates depend on their fit
dataset, never on the matrix they precondition, so each is fitted once per method rather
than once per matrix. Its method's offline ``fit`` cost is a `MeasuredFit`; what is timed and
what is not is in `domain/solver/measurement-protocol.md`. Every other method has nothing to
fit here; neural POD's snapshots come from its checkpoint's predictions over the rows
`pod_fit_rows` names, so it still fits inside its setup.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import assert_never

import torch
from loguru import logger
from torchalg.preconditioners.implementations.pod import (
    LocalProlongatorFit,
    RelativeFloor,
    SmoothedOperator,
    fit_local_prolongator,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg as sparse_vcycle_amg
from torchalg.utils.weak_cache import fresh_memos

from neuralls.composition.generation.ports import SplitStore
from neuralls.composition.generation.split_pinning import pinned_train_rows
from neuralls.composition.preconditioners.fitted_coarse_space import (
    NO_FITTED_COARSE_SPACE,
    FittedCoarseSpace,
    PODBasis,
)
from neuralls.composition.preconditioners.pod_fit import compute_pod_basis
from neuralls.composition.preconditioners.ports import FitDataLoader
from neuralls.composition.preconditioners.reference_matrix import (
    mean_train_matrix,
    train_matrices,
)
from neuralls.domain.linalg import captured_energy_fraction
from neuralls.domain.solver.models.cost import (
    InlineFitStage,
    Known,
    MeasuredFit,
    NotApplicable,
    Unavailable,
)
from neuralls.platform.config.models.coarsening import (
    ALL_SNAPSHOTS,
    LocalPODSACoarseningConfig,
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
)
from neuralls.platform.sparse_io.components import to_components
from neuralls.platform.sparse_io.torch_convert import to_torch_csr
from neuralls.shared.device import (
    FailedTimedRuns,
    TimedRuns,
    is_compute_failure,
    is_out_of_memory,
    release_device_memory,
    repeat_timed_outcome,
)
from neuralls.shared.timing import TimingRepeatPolicy
from neuralls.shared.types import CostProvenance, FitDevice, InnerProductKind

MIN_CAPTURED_ENERGY = 0.95
"""Share of the snapshot energy below which a fitted basis is warned about: the rank is too small."""


class PODRankAboveFitRowsError(ValueError):
    """A POD rank above the number of snapshot rows its fit reads.

    The basis of ``m`` snapshots spans at most ``m`` modes, so the rank cannot be reached on any
    machine: the comparison stops before it fits, and records no result.

    Attributes:
        rank: The configured rank.
        fit_rows: The train-fold rows the fit reads (``n_snapshots`` of them, or all).
        dataset_dir: The fit dataset.
    """

    def __init__(self, rank: int, fit_rows: int, dataset_dir: Path) -> None:
        self.rank = rank
        self.fit_rows = fit_rows
        self.dataset_dir = dataset_dir
        super().__init__(
            f"POD rank {rank} exceeds the {fit_rows} train-fold snapshot rows its fit reads "
            f"from '{dataset_dir}'."
        )


UNMEASURED_FAILURE_REASON = "the fit inputs did not fit in memory on the fit device"
"""Why a fit that failed copying its inputs, before any timed run, has no measured cost."""

FIT_DTYPE = torch.float64
"""Precision of the fit; the SVD of nearly dependent snapshots loses accuracy in float32."""


@dataclass(frozen=True, slots=True)
class NoMethodFit:
    """The method has nothing to fit before its timed setups."""


@dataclass(frozen=True, slots=True)
class FittedPOD:
    """A POD basis fitted once for the method, and what fitting it cost."""

    basis: torch.Tensor
    cost: MeasuredFit


@dataclass(frozen=True, slots=True)
class MethodFitFailed:
    """The method's fit raised; every matrix then records it as a setup failure.

    ``cost`` is the measured fit when a timed run raised, and `Unavailable` when the fit failed
    before any timed run (its inputs did not fit in memory), where no sample exists to keep.
    """

    error: Exception
    cost: MeasuredFit | Unavailable


@dataclass(frozen=True, slots=True)
class FittedLocalSA:
    """A learned local prolongator fitted once for the method, and what fitting it cost."""

    fit: LocalProlongatorFit
    cost: MeasuredFit


type MethodFit = NoMethodFit | FittedPOD | FittedLocalSA | MethodFitFailed


def fit_cost(fit: MethodFit) -> InlineFitStage:
    """The offline fit stage ``fit`` measured: none when the method had nothing to fit here."""
    match fit:
        case NoMethodFit():
            return NotApplicable()
        case FittedPOD(cost=cost) | FittedLocalSA(cost=cost) | MethodFitFailed(cost=cost):
            return cost
        case unreachable:
            assert_never(unreachable)


def fitted_coarse_space(fit: MethodFit) -> FittedCoarseSpace:
    """What every build of the method borrows from its fit; nothing for a failed or absent one.

    A failed fit's builds never run (each matrix records the failure instead), so it hands
    nothing on.
    """
    match fit:
        case FittedPOD(basis=basis):
            return PODBasis(basis)
        case FittedLocalSA(fit=local):
            return local
        case NoMethodFit() | MethodFitFailed():
            return NO_FITTED_COARSE_SPACE
        case unreachable:
            assert_never(unreachable)


def fit_method(
    config: PreconditionerConfig,
    *,
    fit_data: FitDataLoader,
    splits: SplitStore,
    device: torch.device,
    policy: TimingRepeatPolicy,
) -> MethodFit:
    """Fit what ``config`` needs before its timed setups, measuring it on ``device``.

    Args:
        config: The method's preconditioner configuration.
        fit_data: Where the fit dataset's arrays and matrices are read from.
        splits: Where the fit dataset's split is pinned; only train-fold rows are fitted, since
            comparisons draw held-out systems from the test fold.
        device: Device the fit runs and is measured on, resolved once per batch from the
            configured `FitDevice` (`fit_torch_device`).
        policy: Warm-up count, repeat count and statistic of the timed fit.

    Returns:
        `NoMethodFit` for a method without a fit stage here, otherwise the fitted basis or
        local prolongator, or the failure, each with its cost.

    Raises:
        PODRankAboveFitRowsError: A POD rank exceeds the rows its fit reads.
    """
    match config:
        case AMGPreconditionerConfig(coarsening=PODCoarseningConfig() as pod):
            return _fit_pod(pod, fit_data=fit_data, splits=splits, device=device, policy=policy)
        case AMGPreconditionerConfig(coarsening=LocalPODSACoarseningConfig() as local):
            return _fit_local_sa(
                local, config, fit_data=fit_data, splits=splits, device=device, policy=policy
            )
        case _:
            return NoMethodFit()


def needs_fit_device(config: PreconditionerConfig) -> bool:
    """Whether `fit_method` fits a coarse space for ``config``, and so needs the fit device."""
    match config:
        case AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig() | LocalPODSACoarseningConfig()
        ):
            return True
        case _:
            return False


@dataclass(frozen=True, slots=True)
class _Measured[T]:
    """A fit that completed every timed run: its first timed value and its cost."""

    value: T
    cost: MeasuredFit


def _timed[T](
    run: Callable[[], T],
    fingerprint: Callable[[T], int],
    *,
    device: torch.device,
    policy: TimingRepeatPolicy,
) -> _Measured[T] | MethodFitFailed:
    """Time ``run`` under ``policy`` on ``device``; a compute error or OOM fails the method."""
    outcome = repeat_timed_outcome(run, policy, device=device, fingerprint=fingerprint)
    match outcome:
        case TimedRuns(
            value=value, seconds=seconds, samples_seconds=samples, peak_memory_bytes=peak
        ):
            return _Measured(value, _measured(seconds, peak, samples, device))
        case FailedTimedRuns(
            error=error, seconds=seconds, samples_seconds=samples, peak_memory_bytes=peak
        ):
            # A compute failure (`is_compute_failure`): a rank the snapshots cannot reach, a
            # weight that is not positive definite, more Ritz vectors per member than its
            # snapshots span, or no memory left. Anything else is a bug and stops.
            if not is_compute_failure(error):
                raise error
            # The traceback's frames hold the fit inputs on the device; dropping it lets them
            # go with this frame.
            return MethodFitFailed(
                error.with_traceback(None), _measured(seconds, peak, samples, device)
            )
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class _HostFitInputs:
    """What the fit read from disk, still on the host."""

    snapshots: torch.Tensor
    weight: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _PODFitInputs:
    """The fit's inputs on the fit device: kept to report the captured energy afterwards."""

    snapshots: torch.Tensor
    weight: torch.Tensor | None


def _fit_pod(
    cfg: PODCoarseningConfig,
    *,
    fit_data: FitDataLoader,
    splits: SplitStore,
    device: torch.device,
    policy: TimingRepeatPolicy,
) -> FittedPOD | MethodFitFailed:
    # A dataset that cannot be read is a broken input, already gated as current, and stops the
    # comparison, so the read sits outside the failure handling and the timer.
    host = _read_host_inputs(cfg, fit_data=fit_data, splits=splits)
    inputs = _copy_to_device(partial(_pod_inputs_on, host, device))
    match inputs:
        case MethodFitFailed() as failed:
            return failed
        case _PODFitInputs():
            pass
    result = _timed(
        partial(compute_pod_basis, inputs.snapshots, cfg.rank, inner_product=inputs.weight),
        _tensor_fingerprint,
        device=device,
        policy=policy,
    )
    match result:
        case _Measured(value=basis, cost=cost):
            _warn_on_low_capture(cfg, inputs, basis)
            return FittedPOD(basis, cost)
        case MethodFitFailed() as failed:
            # The device tensors are unreferenced before the cache is released: the timed
            # region's frames went with its return, and this frame's reference goes here.
            del inputs
            release_device_memory()
            return failed
        case unreachable:
            assert_never(unreachable)


def _pod_inputs_on(host: _HostFitInputs, device: torch.device) -> _PODFitInputs:
    return _PODFitInputs(
        host.snapshots.to(device), None if host.weight is None else host.weight.to(device)
    )


@dataclass(frozen=True, slots=True)
class _LocalSAFitInputs:
    """The construction members of a local fit: the distinct train-fold matrices, CSR."""

    matrices: tuple[torch.Tensor, ...]


def _fit_local_sa(
    cfg: LocalPODSACoarseningConfig,
    amg: AMGPreconditionerConfig,
    *,
    fit_data: FitDataLoader,
    splits: SplitStore,
    device: torch.device,
    policy: TimingRepeatPolicy,
) -> FittedLocalSA | MethodFitFailed:
    """Fit a learned local prolongator on the train-fold matrices, measuring the fit.

    Each member's SA V-cycle (theta from ``cfg``, depth and sweeps from ``amg``) is set up
    inside the timer, since the snapshots are drawn under it: the offline cost includes the
    snapshot preconditioners.
    """
    # As for POD, the read is outside the failure handling and the timer.
    host = _LocalSAFitInputs(
        tuple(
            to_torch_csr(to_components(matrix))
            for matrix in train_matrices(cfg.dataset_dir, splits, fit_data)
        )
    )
    inputs = _copy_to_device(partial(_local_inputs_on, host, device))
    match inputs:
        case MethodFitFailed() as failed:
            return failed
        case _LocalSAFitInputs():
            pass
    result = _timed(
        partial(_fit_local_prolongator, cfg, amg, inputs.matrices),
        _local_fit_fingerprint,
        device=device,
        policy=policy,
    )
    match result:
        case _Measured(value=fit, cost=cost):
            return FittedLocalSA(fit, cost)
        case MethodFitFailed() as failed:
            del inputs
            release_device_memory()
            return failed
        case unreachable:
            assert_never(unreachable)


def _local_inputs_on(host: _LocalSAFitInputs, device: torch.device) -> _LocalSAFitInputs:
    return _LocalSAFitInputs(tuple(matrix.to(device) for matrix in host.matrices))


def _fit_local_prolongator(
    cfg: LocalPODSACoarseningConfig,
    amg: AMGPreconditionerConfig,
    matrices: Sequence[torch.Tensor],
) -> LocalProlongatorFit:
    """One execution of the local fit: the members' SA setups, then the pooled Ritz fit.

    Every execution clears torchalg's memos first (the protocol's fresh-memo rule): the
    members' matrices are the same objects in every repeat, so without it only the warm-up
    would pay for their memoized Jacobi damping estimates.
    """
    with fresh_memos():
        members = [
            SmoothedOperator(
                matrix,
                sparse_vcycle_amg(
                    theta=cfg.theta,
                    n_levels=amg.n_levels,
                    n_pre=amg.pre_smoothing_steps,
                    n_post=amg.post_smoothing_steps,
                ).setup(matrix),
            )
            for matrix in matrices
        ]
        return fit_local_prolongator(
            members,
            cfg.ritz_per_member,
            RelativeFloor(cfg.eta),
            cfg.theta,
            snapshots_per_member=cfg.snapshots_per_member,
            cg_steps=cfg.cg_steps,
            seed=cfg.seed,
        )


def _measured(
    seconds: float, peak_bytes: int, samples: tuple[float, ...], device: torch.device
) -> MeasuredFit:
    return MeasuredFit(
        Known(seconds, peak_bytes, CostProvenance.MEASURED), samples, FitDevice(device.type)
    )


def _tensor_fingerprint(fitted: torch.Tensor) -> int:
    """A hash of the fitted bytes: the fit is deterministic on one device, so repeats must agree."""
    return hash(fitted.detach().cpu().numpy().tobytes())


def _local_fit_fingerprint(fit: LocalProlongatorFit) -> int:
    """A hash of the fitted candidates' bytes, as for a POD basis."""
    return _tensor_fingerprint(fit.candidates)


def pod_fit_rows(
    cfg: PODCoarseningConfig | NeuralPODCoarseningConfig, splits: SplitStore
) -> list[int]:
    """The train-fold rows the basis of ``cfg`` is made of, read or predicted.

    Comparisons draw held-out systems from the test fold, so no basis sees one it is tested on.

    Raises:
        PODRankAboveFitRowsError: The rank exceeds them.
    """
    train = list(pinned_train_rows(cfg.dataset_dir, splits))
    match cfg:
        case PODCoarseningConfig():
            rows = train[: cfg.inline_fit_rows(len(train))]
        case NeuralPODCoarseningConfig(n_snapshots=count):
            rows = train if count == ALL_SNAPSHOTS else train[:count]
        case unreachable:
            assert_never(unreachable)
    if cfg.rank > len(rows):
        raise PODRankAboveFitRowsError(cfg.rank, len(rows), cfg.dataset_dir)
    return rows


def require_reachable_rank(config: PreconditionerConfig, splits: SplitStore) -> None:
    """Refuse a POD method whose basis cannot reach its rank, from the pinned split alone.

    Raises:
        PODRankAboveFitRowsError: The rank exceeds the rows the fit reads.
    """
    match config:
        case AMGPreconditionerConfig(
            coarsening=(PODCoarseningConfig() | NeuralPODCoarseningConfig()) as pod
        ):
            pod_fit_rows(pod, splits)
        case _:
            pass


def _read_host_inputs(
    cfg: PODCoarseningConfig, *, fit_data: FitDataLoader, splits: SplitStore
) -> _HostFitInputs:
    """The train-fold snapshots of ``cfg`` and its inner-product weight, in float64 on the host.

    Raises:
        PODRankAboveFitRowsError: The rank exceeds the rows the fit reads.
    """
    rows = pod_fit_rows(cfg, splits)
    _, solutions = fit_data.dense(cfg.dataset_dir)
    snapshots = torch.as_tensor(solutions[rows], dtype=FIT_DTYPE)
    return _HostFitInputs(snapshots, _host_weight(cfg, fit_data=fit_data, splits=splits))


def _copy_to_device[T](copy: Callable[[], T]) -> T | MethodFitFailed:
    """Copy the fit's inputs to their device; running out of memory there fails the method.

    No timed run happened, so the failure's cost is `Unavailable`. Its traceback is dropped and
    the cache released once the partial copies are unreferenced.
    """
    try:
        return copy()
    except Exception as error:
        if not is_out_of_memory(error):
            raise
        failed = MethodFitFailed(error.with_traceback(None), Unavailable(UNMEASURED_FAILURE_REASON))
    release_device_memory()
    return failed


def _warn_on_low_capture(
    cfg: PODCoarseningConfig, inputs: _PODFitInputs, basis: torch.Tensor
) -> None:
    """Warn when the basis misses much of the snapshot energy; a diagnostic, never measured."""
    captured = captured_energy_fraction(inputs.snapshots, basis, weight=inputs.weight)
    if captured < MIN_CAPTURED_ENERGY:
        logger.warning(
            "POD rank {} on {} captures {:.1%} of the snapshot energy, below {:.0%}; "
            "the coarse space misses much of the snapshots.",
            cfg.rank,
            cfg.dataset_dir,
            captured,
            MIN_CAPTURED_ENERGY,
        )


def _host_weight(
    cfg: PODCoarseningConfig, *, fit_data: FitDataLoader, splits: SplitStore
) -> torch.Tensor | None:
    """``None`` for the Euclidean inner product, else the train-fold mean matrix as torch CSR."""
    match cfg.inner_product:
        case InnerProductKind.EUCLIDEAN:
            return None
        case InnerProductKind.ENERGY:
            mean = mean_train_matrix(cfg.dataset_dir, splits, fit_data)
            return to_torch_csr(to_components(mean))
        case unreachable:
            assert_never(unreachable)
