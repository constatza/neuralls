"""Tests for run_case_pipeline's composition of the generate, sweep, and compare stages."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from neuralls.composition.assignments.case_pipeline import ForcePolicy, run_case_pipeline
from neuralls.composition.assignments.training_batch import AssignmentSweepResult
from neuralls.composition.comparison.models import ComparisonParams
from neuralls.platform.config.case_path import CaseConfigPath
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

CASE_CONFIG = CaseConfigPath.resolve(Path("workspace/case.toml"))


@dataclass
class _PipelineMocks:
    generate: MagicMock
    sweep: MagicMock
    load_cfg: MagicMock
    compare: MagicMock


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
            return_value=["comparison-outcome"],
        )
    )
    return _PipelineMocks(generate=generate, sweep=sweep, load_cfg=load_cfg, compare=compare)


@pytest.mark.parametrize(
    ("declared", "assignments", "comparisons"),
    [
        ({"has_comparisons": False}, ["assignment-result"], []),
        (
            {"has_comparisons": False, "has_sweeps": True},
            ["assignment-result"],
            ["comparison-outcome"],
        ),
        ({"has_comparisons": True, "has_assignments": False}, [], ["comparison-outcome"]),
        ({"has_comparisons": True}, ["assignment-result"], ["comparison-outcome"]),
    ],
    ids=["no-comparisons", "only-sweeps", "no-assignments", "assignments-and-comparisons"],
)
def test_runs_only_the_stages_the_case_config_declares(
    declared: dict[str, bool], assignments: list[str], comparisons: list[str]
) -> None:
    """Generation always runs; a comparison-only case (POD bases fit inline) skips the
    assignment sweep instead of hitting load_assignment_batch's "no assignments" error."""
    with ExitStack() as stack:
        mocks = _patch_pipeline(stack, **declared)
        assignment_results, comparison_outcomes = run_case_pipeline(
            CASE_CONFIG, MagicMock(), timings=InMemoryGenerationTimingStore()
        )

    mocks.generate.assert_called_once()
    mocks.load_cfg.assert_called_once()
    assert mocks.sweep.call_count == len(assignments)
    assert mocks.compare.call_count == len(comparisons)
    assert assignment_results == assignments
    assert comparison_outcomes == comparisons


def test_threads_force_flags_to_each_stage() -> None:
    case_config_path = CASE_CONFIG
    settings = MagicMock()
    with ExitStack() as stack:
        mocks = _patch_pipeline(stack, has_comparisons=True)
        run_case_pipeline(
            case_config_path,
            settings,
            force=ForcePolicy(train=True, compare=True),
            timings=InMemoryGenerationTimingStore(),
        )

    sweep_kwargs = mocks.sweep.call_args.kwargs
    assert sweep_kwargs["force"] is True
    assert "force_generate" not in sweep_kwargs  # training never generates

    compare_args = mocks.compare.call_args.args
    compare_params = next(arg for arg in compare_args if isinstance(arg, ComparisonParams))
    assert compare_params.force is True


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
            side_effect=lambda *a, **k: call_order.append("compare") or [],
        ),
    ):
        run_case_pipeline(CASE_CONFIG, MagicMock(), timings=InMemoryGenerationTimingStore())

    assert call_order == ["generate", "sweep", "release", "compare"]


def test_hands_the_comparison_stage_the_case_path_it_was_given() -> None:
    """The comparison session tag must carry the very path `report` looks sessions up by."""
    with ExitStack() as stack:
        mocks = _patch_pipeline(stack, has_comparisons=True)
        run_case_pipeline(
            CASE_CONFIG, MagicMock(), force=ForcePolicy(), timings=InMemoryGenerationTimingStore()
        )

    assert mocks.compare.call_args.args[1] is CASE_CONFIG
