"""Fit a POD basis from a snapshot matrix: the one place neuralls calls torchalg's `fit_pod`."""

from __future__ import annotations

import torch
from torchalg.utils.pod_basis import BasisRoute, FixedRank, WeightedInnerProduct, fit_pod
from torchalg.utils.spans import Snapshots

EUCLIDEAN_ROUTE = BasisRoute.GRAM
"""Basis route of the Euclidean fit: the cheap Gram route. torchalg refuses it (a `ValueError`,
never a silent SVD fallback) when the kept modes fall below its accuracy floor, and the
comparison records that refusal as the method's setup failure."""


def compute_pod_basis(
    snapshots: torch.Tensor, rank: int, *, inner_product: torch.Tensor | None = None
) -> torch.Tensor:
    """Truncated POD basis of ``snapshots`` (one per row), Euclidean or in the ``inner_product`` norm.

    Args:
        snapshots: Strided floating-point matrix of shape ``(N, n_dofs)``.
        rank: Number of modes kept; at least 1.
        inner_product: Weight matrix ``W`` for POD in the ``W``-norm; ``None`` is Euclidean.

    Returns:
        The basis, shape ``(n_dofs, rank)``.

    Raises:
        ValueError: If torchalg refuses the snapshots, the rank or the weight.
    """
    method = EUCLIDEAN_ROUTE if inner_product is None else WeightedInnerProduct(inner_product)
    return fit_pod(Snapshots(snapshots), FixedRank(rank), method).basis
