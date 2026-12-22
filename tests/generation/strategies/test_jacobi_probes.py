"""Tests for JacobiProbesStrategy."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

import neuralls.domain.generation.strategies  # noqa: F401  (registers every strategy)
from neuralls.domain.generation.runner import run_generation
from tests.generation_support import residual_trace_rows


def test_jacobi_probes_rows_satisfy_the_equation_and_are_seed_determined(
    spd_matrix: np.ndarray,
) -> None:
    """One row per probe, ``r = A x`` for every row, and the same seed gives the same rows."""
    cfg = {"samples": 5, "seed": 7, "stop": 8}

    first = residual_trace_rows(run_generation("jacobi_probes", spd_matrix, cfg=cfg))
    again = residual_trace_rows(run_generation("jacobi_probes", spd_matrix, cfg=cfg))

    traces, repeat = first.residual_traces, again.residual_traces
    assert traces is not None and repeat is not None
    n = spd_matrix.shape[0]
    assert (traces.residuals.shape, traces.solutions.shape) == ((5, n), (5, n))
    np.testing.assert_allclose(traces.residuals, traces.solutions @ spd_matrix.T, rtol=1e-10)
    np.testing.assert_array_equal(traces.residuals, repeat.residuals)
    np.testing.assert_array_equal(traces.solutions, repeat.solutions)


def test_jacobi_probes_samples_minus_one_rejected(spd_matrix: np.ndarray) -> None:
    """samples=-1 is rejected at config construction: no archive source exists."""
    with pytest.raises(ValidationError):
        residual_trace_rows(
            run_generation(
                "jacobi_probes",
                spd_matrix,
                cfg={"samples": -1, "seed": 0, "stop": 5},
            )
        )
