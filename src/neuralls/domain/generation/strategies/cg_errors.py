"""CG-error snapshots: Gaussian probes propagated by a fixed number of CG iterations.

Each probe ``z ~ N(0, I)`` is the known solution of ``A x = b`` with ``b = A z``. CG runs
exactly ``stop`` iterations from ``x_0 = 0``, and each probe's row is the final pair
``(r_k, e_k = z - x_k)``, ``k = stop``, optionally scaled per row (``snapshot_scaling``).
These rows are the POD-CG snapshot source.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neuralls.domain.normalization import ResidualTraceSamples
from neuralls.shared.types import SystemMatrix

from ..interfaces import ArchiveData, FinalIterateSolverCallable, ResidualTraceRows
from ..ports import ArchiveSource
from ..runner import register_single_rhs_strategy
from ..strategy_configs import CgErrorsConfig
from ..trajectory import cg_final_errors, draw_probes, scale_rows
from ..transforms import ComputeRhsTransform


@register_single_rhs_strategy
class CgErrorsStrategy:
    """Generate ``(r_k, e_k)`` snapshot rows from CG runs on Gaussian probes."""

    name = "cg_errors"
    ConfigType = CgErrorsConfig

    def generate(
        self,
        matrix: SystemMatrix,
        *,
        cfg: dict[str, Any],
        solver: FinalIterateSolverCallable,
        archive_source: ArchiveSource,
        single_rhs: np.ndarray | None = None,
        archive: ArchiveData | None = None,
    ) -> ResidualTraceRows:
        """Generate CG-error snapshot rows.

        Registered as a single-RHS strategy only to receive the CG solver: the probes
        are its own systems, so ``archive_source``, ``single_rhs`` and ``archive`` are
        ignored.

        Args:
            matrix: System matrix (already scaled).
            cfg: Configuration dictionary, validated against ``CgErrorsConfig``.
            solver: Final-iterate CG solver.
            archive_source: Unused.
            single_rhs: Unused.
            archive: Unused.

        Returns:
            ResidualTraceRows: ``residuals`` holds ``r_k`` and ``solutions`` holds ``e_k``,
                one row per probe.
        """
        del archive_source, single_rhs, archive
        config = CgErrorsConfig(**cfg)
        rng = np.random.default_rng(config.seed)
        probes = draw_probes(rng, config.samples, matrix.shape[0], "gaussian")
        rhs = ComputeRhsTransform(matrix).transform(probes)
        final = cg_final_errors(matrix, rhs, probes, config.stop, solver)
        residuals, errors = scale_rows(final.residuals, final.errors, config.snapshot_scaling)
        return ResidualTraceRows(
            matrix=matrix,
            residual_traces=ResidualTraceSamples(residuals=residuals, solutions=errors),
        )
