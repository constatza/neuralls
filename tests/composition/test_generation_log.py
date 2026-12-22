"""Generation outcomes reach the operator log once each, with their facts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from neuralls.composition.generation.generation_log import (
    log_planned_notices,
    logged_batches,
    render_row_cap,
    render_solve_notice,
)
from neuralls.domain.generation.batch import SampleBatch
from neuralls.domain.generation.batch_plan import BatchPlan
from neuralls.domain.generation.notices import (
    RowCapSource,
    RowsCapped,
    SolveNotConverged,
)
from neuralls.domain.generation.orchestration import BatchStream
from neuralls.domain.generation.scalar_aggregate import ScalarAggregator

type CapturedLog = Callable[[str], list[str]]

_CAP = RowsCapped("solution_archive", 20, 15, RowCapSource.ARCHIVE_PAIRS)
_NOT_CONVERGED = SolveNotConverged(row=1, exit_code=500, residual=1.5e-3)
_CAP_LINE = (
    "Strategy 'solution_archive' requested 20 rows but its archive (matrix, file) pairs "
    "supply 15 rows: emitting 15 rows."
)
_NOT_CONVERGED_LINE = (
    "Strategy 'gaussian_inverse' (binding 0): CG did not converge on row 1 "
    "(exit_code=500, residual: 1.50e-03)."
)


@pytest.fixture
def noticed_batch() -> SampleBatch:
    """Four rows of one strategy on binding 0, carrying one solve notice."""
    return SampleBatch(
        binding_index=0,
        strategy_name="gaussian_inverse",
        rhs=np.zeros((4, 3)),
        solutions=np.zeros((4, 3)),
        row_kind_codes=np.zeros(4, dtype=np.uint8),
        matrix_sample_index=np.zeros(4, dtype=np.int64),
        parameter_vectors=(),
        notices=(_NOT_CONVERGED,),
    )


@pytest.fixture
def capped_stream(noticed_batch: SampleBatch) -> BatchStream:
    """A planned cap and the noticed batch cut into two slices, as generate_batches cuts it."""
    return BatchStream(
        plan=BatchPlan(bindings=()),
        single_matrix=True,
        matrix_sample_ids=(0,),
        batches=iter((noticed_batch.slice(0, 2), noticed_batch.slice(2, 4))),
        matrix_for=lambda sample_id: np.eye(3),
        scale=ScalarAggregator(),
        notices=(_CAP,),
    )


def test_a_row_cap_and_a_solve_notice_each_render_one_line() -> None:
    assert (render_row_cap(_CAP), render_solve_notice("gaussian_inverse", 0, _NOT_CONVERGED)) == (
        _CAP_LINE,
        _NOT_CONVERGED_LINE,
    )


def test_each_notice_is_logged_once(capped_stream: BatchStream, captured_log: CapturedLog) -> None:
    warnings = captured_log("WARNING")

    log_planned_notices(capped_stream)
    written = list(logged_batches(capped_stream))

    assert [len(batch) for batch in written] == [2, 2]
    assert warnings == [_CAP_LINE, _NOT_CONVERGED_LINE]
