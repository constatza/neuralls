"""Jacobi-filtered probe snapshots: random vectors damped by weighted-Jacobi sweeps.

Instead of deriving "algebraically smooth" error snapshots from CG trajectories
(``cg_errors.py``), this strategy synthesizes them directly: random probe vectors are
passed through ``stop`` weighted-Jacobi damping sweeps, and each probe's row is its
final, fully-damped state. A Jacobi
smoother's error-propagation operator G = I - omega D^-1 A quickly attenuates any
direction it handles well, so what survives after ``stop`` sweeps is, by
construction, smoother-resistant — exactly the directions a multigrid coarse-grid
correction needs to cover. These rows are the POD-JP snapshot source.

The damping sweep itself is torchalg's (``apply_jacobi_damping``, or its
sparse ``JacobiSmoother`` for CSR), so "algebraically smooth" means the same weighted-
Jacobi map the AMG smoother runs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neuralls.domain.normalization import ResidualTraceSamples
from neuralls.shared.types import SystemMatrix

from ..interfaces import ArchiveData, ResidualTraceRows
from ..runner import register_strategy
from ..strategy_configs import JacobiProbesConfig
from ..trajectory import draw_probes, jacobi_final_probes, scale_rows


@register_strategy
class JacobiProbesStrategy:
    """Generate ``(A e_k, e_k)`` snapshot rows by Jacobi-damping random probes."""

    name = "jacobi_probes"
    ConfigType = JacobiProbesConfig

    def generate(
        self,
        matrix: SystemMatrix,
        *,
        cfg: dict[str, Any],
        archive: ArchiveData | None = None,
    ) -> ResidualTraceRows:
        """Generate Jacobi-filtered probe snapshot rows.

        Args:
            matrix: System matrix (already scaled).
            cfg: Configuration dictionary, validated against ``JacobiProbesConfig``.
            archive: Unused: the probes are drawn, never read.

        Returns:
            ResidualTraceRows: ``solutions`` holds the damped probes ``e_k`` and
                ``residuals`` holds ``A e_k``, one row per probe.
        """
        del archive
        config = JacobiProbesConfig(**cfg)
        rng = np.random.default_rng(config.seed)
        probes = draw_probes(rng, config.samples, matrix.shape[0], config.probe_distribution)
        probes = probes.astype(matrix.dtype, copy=False)
        final = jacobi_final_probes(matrix, probes, config.stop, config.omega)
        residuals, errors = scale_rows(final.residuals, final.solutions, config.snapshot_scaling)
        return ResidualTraceRows(
            matrix=matrix,
            residual_traces=ResidualTraceSamples(residuals=residuals, solutions=errors),
        )
