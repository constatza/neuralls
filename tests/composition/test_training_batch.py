"""A train unit's sweep: its one child measured from outside dlkit, its outcome, its refusals.

dlkit reports ``duration_seconds=0.0`` for every executor, so the fit record's wall time is the
span `_ChildUsage` measures from dispatch to end; it also frees device memory after every
child, success or failure, since dlkit runs children in-process with no allocator reset.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from dlkit.common import ChildFailure, ChildOutcome, ChildPlannedEvent, ChildSuccess
from dlkit.common.results import EvaluationResult, MultiRunResult, WorkflowResult

from neuralls.composition.assignments.train_inputs import (
    DlkitOverridesError,
    require_no_dlkit_overrides,
)
from neuralls.composition.assignments.training_batch import (
    TrainingFailed,
    UnmeasuredChildError,
    _ChildUsage,
    _FitData,
    _sweep_outcome,
)
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.platform.storage.trained_model import TrainedModelFiles
from neuralls.shared.device import ResourceUsage, ResourceUsageToken
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import AssignmentId, DatasetId

_MODULE = "neuralls.composition.assignments.training_batch"
USAGE = ResourceUsage(wall_time_seconds=1.5, peak_memory_bytes=2048)


@pytest.fixture
def released() -> Iterator[MagicMock]:
    """`_ChildUsage` with its device calls stood in for; the memory release it makes."""
    with (
        patch(f"{_MODULE}.resolve_device"),
        patch(
            f"{_MODULE}.begin_resource_usage",
            return_value=ResourceUsageToken(device=MagicMock(), start=0.0, rss_before=0),
        ),
        patch(f"{_MODULE}.end_resource_usage", return_value=USAGE),
        patch(f"{_MODULE}.release_device_memory") as release,
    ):
        yield release


def _failure(child_id: str) -> ChildFailure:
    return ChildFailure(
        child_id=child_id,
        label=child_id,
        exception_type="RuntimeError",
        message="boom",
        run_id=None,
        stage=None,
    )


def test_a_planned_child_is_measured_from_dispatch_to_its_end(released: MagicMock) -> None:
    usage = _ChildUsage()
    usage.on_planned(
        ChildPlannedEvent(child_id="c", label="c", run_name="r", tags={}, params={}, metadata={})
    )

    usage.on_finished(_failure("c"))

    assert usage.of("c") == USAGE
    released.assert_called_once_with()


def test_a_child_never_dispatched_is_unmeasured_but_still_frees_memory(
    released: MagicMock,
) -> None:
    usage = _ChildUsage()

    usage.on_finished(_failure("never-planned"))

    with pytest.raises(UnmeasuredChildError) as unmeasured:
        usage.of("never-planned")
    assert unmeasured.value.child_id == "never-planned"
    released.assert_called_once_with()


@pytest.mark.parametrize(
    ("children", "error"),
    [
        ((_failure("net"),), "boom"),
        (
            (
                ChildSuccess(
                    child_id="net",
                    label="net",
                    run_id="run",
                    result=EvaluationResult(
                        predictions=None,
                        targets=None,
                        metrics={},
                        figures={},
                        duration_seconds=0.0,
                    ),
                ),
            ),
            "the training sweep's child returned a EvaluationResult",
        ),
        ((), "the training sweep returned 0 children, not one"),
    ],
    ids=["child-failed", "not-a-training-result", "no-child"],
)
def test_a_sweep_without_one_trained_child_fails_its_assignment(
    children: tuple[ChildOutcome[WorkflowResult], ...],
    error: str,
    training_presentation: TrainingPresentation,
) -> None:
    prepared = SimpleNamespace(
        assignment=SimpleNamespace(spec=SimpleNamespace(assignment_id="net")),
        presentation=training_presentation,
    )

    outcome = _sweep_outcome(
        MultiRunResult(parent_run_id="parent", children=children),
        prepared,
        _ChildUsage(),
        _FitData(DatasetId("training"), parse_digest("sha256:" + "0" * 64)),
        MagicMock(spec=TrainedModelFiles),
    )

    assert outcome == TrainingFailed(AssignmentId("net"), error)


def test_dlkit_environment_overrides_are_refused_by_name() -> None:
    with pytest.raises(DlkitOverridesError) as refused:
        require_no_dlkit_overrides({"PATH": "/bin", "DLKIT_SEED": "1", "DLKIT_DEVICE": "cpu"})

    assert refused.value.variables == ("DLKIT_DEVICE", "DLKIT_SEED")
