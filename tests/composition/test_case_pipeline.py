"""Tests for run_case_pipeline's composition of the generate, sweep, compare and report stages."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from neuralls.composition.assignments.case_pipeline import (
    CaseComparison,
    Compared,
    NotCompared,
    run_case_pipeline,
)
from neuralls.composition.assignments.training_batch import AssignmentSweepResult
from neuralls.platform.config.case_path import CaseConfigPath
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

CASE_CONFIG = CaseConfigPath.resolve(Path("workspace/case.toml"))
REPORT_DIR = Path("reports/case")
COMPARED = Compared(("comparison-outcome",), REPORT_DIR)


@dataclass
class _PipelineMocks:
    generate: MagicMock
    sweep: MagicMock
    load_cfg: MagicMock
    compare: MagicMock
    report: MagicMock


def _patch_pipeline(
    stack: ExitStack,
    *,
    has_comparisons: bool,
    has_assignments: bool = True,
    has_sweeps: bool = False,
) -> _PipelineMocks:
    cfg = MagicMock(
        comparisons=(MagicMock(),) if has_comparisons else (),
        comparison_sweeps=(MagicMock(),) if has_sweeps else (),
        assignments=(MagicMock(),) if has_assignments else (),
    )
    generate = stack.enter_context(
        patch("neuralls.composition.assignments.case_pipeline.generate_batch")
    )
    sweep = stack.enter_context(
        patch(
            "neuralls.composition.assignments.case_pipeline.run_assignment_sweep",
            return_value=AssignmentSweepResult(results=["assignment-result"], session=None),
        )
    )
    load_cfg = stack.enter_context(
        patch(
            "neuralls.composition.assignments.case_pipeline.load_validated_case_config",
            return_value=(cfg, MagicMock()),
        )
    )
    compare = stack.enter_context(
        patch(
            "neuralls.composition.assignments.case_pipeline.run_loaded_comparison_batch",
            return_value=("comparison-outcome",),
        )
    )
    report = stack.enter_context(
        patch(
            "neuralls.composition.assignments.case_pipeline.run_loaded_case_report",
            return_value=REPORT_DIR,
        )
    )
    return _PipelineMocks(
        generate=generate, sweep=sweep, load_cfg=load_cfg, compare=compare, report=report
    )


@pytest.mark.parametrize(
    ("declared", "assignments", "comparison"),
    [
        ({"has_comparisons": False}, ["assignment-result"], NotCompared()),
        ({"has_comparisons": False, "has_sweeps": True}, ["assignment-result"], COMPARED),
        ({"has_comparisons": True, "has_assignments": False}, [], COMPARED),
        ({"has_comparisons": True}, ["assignment-result"], COMPARED),
    ],
    ids=["no-comparisons", "only-sweeps", "no-assignments", "assignments-and-comparisons"],
)
def test_runs_only_the_stages_the_case_config_declares(
    declared: dict[str, bool], assignments: list[str], comparison: CaseComparison
) -> None:
    """Generation always runs; a comparison-only case (POD bases fit inline) skips the
    assignment sweep instead of hitting load_assignment_batch's "no assignments" error."""
    with ExitStack() as stack:
        mocks = _patch_pipeline(stack, **declared)
        assignment_results, outcome = run_case_pipeline(
            CASE_CONFIG, MagicMock(), timings=InMemoryGenerationTimingStore()
        )

    mocks.generate.assert_called_once()
    mocks.load_cfg.assert_called_once()
    assert mocks.sweep.call_count == len(assignments)
    compared = isinstance(comparison, Compared)
    assert (mocks.compare.call_count, mocks.report.call_count) == (compared, compared)
    assert (assignment_results, outcome) == (assignments, comparison)


def test_threads_force_train_to_the_sweep() -> None:
    with ExitStack() as stack:
        mocks = _patch_pipeline(stack, has_comparisons=True)
        run_case_pipeline(
            CASE_CONFIG, MagicMock(), force_train=True, timings=InMemoryGenerationTimingStore()
        )

    assert mocks.sweep.call_args.kwargs["force"] is True


def test_stages_run_in_order_with_device_memory_released_before_comparison() -> None:
    """Generation is run_case_pipeline's own explicit first stage, the same function
    `neuralls generate` uses, not a trigger buried inside training. Comparisons resolve
    checkpoints from a sweep that already ran. Training and comparison share one process
    with no allocator reset of their own, so a CUDA-heavy sweep would otherwise leave the
    caching allocator holding blocks that starve the comparison stage.
    """
    call_order: list[str] = []
    with (
        patch(
            "neuralls.composition.assignments.case_pipeline.generate_batch",
            side_effect=lambda *a, **k: call_order.append("generate"),
        ),
        patch(
            "neuralls.composition.assignments.case_pipeline.run_assignment_sweep",
            side_effect=lambda *a, **k: (
                call_order.append("sweep") or AssignmentSweepResult(results=[], session=None)
            ),
        ),
        patch(
            "neuralls.composition.assignments.case_pipeline.load_validated_case_config",
            return_value=(MagicMock(comparisons=(MagicMock(),)), MagicMock()),
        ),
        patch(
            "neuralls.composition.assignments.case_pipeline.release_device_memory",
            side_effect=lambda: call_order.append("release"),
        ),
        patch(
            "neuralls.composition.assignments.case_pipeline.run_loaded_comparison_batch",
            side_effect=lambda *a, **k: call_order.append("compare") or (),
        ),
        patch(
            "neuralls.composition.assignments.case_pipeline.run_loaded_case_report",
            side_effect=lambda *a, **k: call_order.append("report") or REPORT_DIR,
        ),
    ):
        run_case_pipeline(CASE_CONFIG, MagicMock(), timings=InMemoryGenerationTimingStore())

    assert call_order == ["generate", "sweep", "release", "compare", "report"]


def test_hands_the_compare_and_report_stages_the_case_path_it_was_given() -> None:
    """Compare and report write under the case path's directory, so both get that very path."""
    with ExitStack() as stack:
        mocks = _patch_pipeline(stack, has_comparisons=True)
        run_case_pipeline(CASE_CONFIG, MagicMock(), timings=InMemoryGenerationTimingStore())

    assert mocks.compare.call_args.args[1] is CASE_CONFIG
    assert mocks.report.call_args.args[1] is CASE_CONFIG
