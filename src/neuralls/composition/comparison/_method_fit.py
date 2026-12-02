"""The one-off fit a method runs inside the comparison, before its per-matrix timed setups.

A POD method's basis depends on its fit dataset, never on the matrix it preconditions, so it is
fitted once per method rather than once per matrix. The train fold, the energy weight and the
host-to-device copy are read first, outside the timer; the measured region is
``compute_pod_basis`` alone, run as a discarded warm-up plus timed repeats under the comparison's
`TimingRepeatPolicy`, on the configured `FitDevice`. The method's offline ``fit`` cost
(`MEASURED`) is the policy's statistic over the repeats, kept with its samples and device. Every
other method has nothing to fit here; neural POD's snapshots come from its checkpoint's
predictions, so it still fits inside its setup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import torch
from loguru import logger
from torchalg.utils.pod_basis import compute_pod_basis

from neuralls.composition.generation.ports import SplitStore
from neuralls.composition.generation.split_pinning import pinned_train_rows
from neuralls.composition.preconditioners.ports import FitDataLoader
from neuralls.composition.preconditioners.reference_matrix import mean_train_matrix
from neuralls.domain.linalg import captured_energy_fraction
from neuralls.domain.solver.models.cost import Known, MeasuredFit, NotApplicable
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
)
from neuralls.platform.sparse_io.components import to_components
from neuralls.platform.sparse_io.torch_convert import to_torch_csr
from neuralls.shared.device import (
    FailedTimedRuns,
    TimedRuns,
    fit_torch_device,
    release_device_memory,
    repeat_timed_outcome,
)
from neuralls.shared.timing import TimingRepeatPolicy
from neuralls.shared.types import CostProvenance, FitDevice, InnerProductKind

MIN_CAPTURED_ENERGY = 0.95
"""Share of the snapshot energy below which a fitted basis is warned about: the rank is too small."""

FIT_FAILURES = (ValueError, torch.linalg.LinAlgError, torch.OutOfMemoryError)
"""Compute errors that become the method's setup failure: a rank the snapshots cannot reach, a
weight that is not positive definite, running out of memory. Anything else is a bug and stops."""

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
    """The method's fit raised; every matrix then records it as a setup failure."""

    error: Exception
    cost: MeasuredFit


type MethodFit = NoMethodFit | FittedPOD | MethodFitFailed


def fit_cost(fit: MethodFit) -> NotApplicable | MeasuredFit:
    """The offline fit stage ``fit`` measured: none when the method had nothing to fit here."""
    match fit:
        case NoMethodFit():
            return NotApplicable()
        case FittedPOD(cost=cost) | MethodFitFailed(cost=cost):
            return cost
        case unreachable:
            assert_never(unreachable)


def fit_method(
    config: PreconditionerConfig,
    *,
    fit_data: FitDataLoader,
    splits: SplitStore,
    fit_device: FitDevice,
    policy: TimingRepeatPolicy,
) -> MethodFit:
    """Fit what ``config`` needs before its timed setups, measuring it on ``fit_device``.

    Args:
        config: The method's preconditioner configuration.
        fit_data: Where the fit dataset's arrays and matrices are read from.
        splits: Where the fit dataset's split is pinned; only train-fold rows are fitted, since
            comparisons draw held-out systems from the test fold.
        fit_device: Device the fit runs and is measured on; CUDA must be visible when asked for.
        policy: Warm-up count, repeat count and statistic of the timed fit.

    Returns:
        `NoMethodFit` for a method without a fit stage here, otherwise the fitted basis or the
        failure, each with its measured cost.
    """
    match config:
        case AMGPreconditionerConfig(coarsening=PODCoarseningConfig() as pod):
            return _fit_pod(
                pod,
                fit_data=fit_data,
                splits=splits,
                fit_device=fit_device,
                device=fit_torch_device(fit_device),
                policy=policy,
            )
        case _:
            return NoMethodFit()


@dataclass(frozen=True, slots=True)
class _PODFitInputs:
    """What the fit read: kept only to report the captured energy after the measured region."""

    snapshots: torch.Tensor
    weight: torch.Tensor | None


def _fit_pod(
    cfg: PODCoarseningConfig,
    *,
    fit_data: FitDataLoader,
    splits: SplitStore,
    fit_device: FitDevice,
    device: torch.device,
    policy: TimingRepeatPolicy,
) -> FittedPOD | MethodFitFailed:
    # A dataset that cannot be read is a broken input, already gated as current, and stops the
    # comparison, so the read sits outside the failure handling and the timer.
    inputs = _pod_fit_inputs(cfg, fit_data=fit_data, splits=splits, device=device)

    def fit() -> torch.Tensor:
        return compute_pod_basis(inputs.snapshots, cfg.rank, inner_product=inputs.weight)

    outcome = repeat_timed_outcome(fit, policy, device=device, fingerprint=_basis_fingerprint)
    match outcome:
        case TimedRuns(
            value=basis, seconds=seconds, samples_seconds=samples, peak_memory_bytes=peak
        ):
            cost = _measured(seconds, peak, samples, fit_device)
            _warn_on_low_capture(cfg, inputs, basis)
            return FittedPOD(basis, cost)
        case FailedTimedRuns(
            error=error, seconds=seconds, samples_seconds=samples, peak_memory_bytes=peak
        ):
            if not isinstance(error, FIT_FAILURES):
                raise error
            # The traceback's frames hold the snapshots and weight on the device; dropping it
            # frees them before the method's matrices run.
            release_device_memory()
            return MethodFitFailed(
                error.with_traceback(None), _measured(seconds, peak, samples, fit_device)
            )
        case unreachable:
            assert_never(unreachable)


def _measured(
    seconds: float, peak_bytes: int, samples: tuple[float, ...], fit_device: FitDevice
) -> MeasuredFit:
    return MeasuredFit(Known(seconds, peak_bytes, CostProvenance.MEASURED), samples, fit_device)


def _basis_fingerprint(basis: torch.Tensor) -> int:
    """A hash of the basis bytes: the fit is deterministic on one device, so repeats must agree."""
    return hash(basis.detach().cpu().numpy().tobytes())


def _pod_fit_inputs(
    cfg: PODCoarseningConfig, *, fit_data: FitDataLoader, splits: SplitStore, device: torch.device
) -> _PODFitInputs:
    """The train-fold snapshots of ``cfg`` and its inner-product weight, in float64 on ``device``."""
    train = list(pinned_train_rows(cfg.dataset_dir, splits))
    _, solutions = fit_data.dense(cfg.dataset_dir)
    rows = solutions[train]
    snapshots = torch.as_tensor(rows[: cfg.inline_fit_rows(len(rows))], dtype=FIT_DTYPE).to(device)
    return _PODFitInputs(
        snapshots, _inner_product_weight(cfg, fit_data=fit_data, splits=splits, device=device)
    )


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


def _inner_product_weight(
    cfg: PODCoarseningConfig, *, fit_data: FitDataLoader, splits: SplitStore, device: torch.device
) -> torch.Tensor | None:
    """``None`` for the Euclidean inner product, else the train-fold mean matrix as torch CSR."""
    match cfg.inner_product:
        case InnerProductKind.EUCLIDEAN:
            return None
        case InnerProductKind.ENERGY:
            mean = mean_train_matrix(cfg.dataset_dir, splits, fit_data)
            return to_torch_csr(to_components(mean)).to(device)
        case unreachable:
            assert_never(unreachable)
