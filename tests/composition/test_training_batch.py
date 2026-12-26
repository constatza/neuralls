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
from dlkit.common import ChildFailure, ChildOutcome, ChildPlannedEvent
from dlkit.common.results import MultiRunResult, WorkflowResult

from neuralls.composition.assignments.training_batch import (
    TrainingFailed,
    UnmeasuredChildError,
    _ChildUsage,
    _sweep_outcome,
)
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.platform.storage.dataset_hold import DatasetHold
from neuralls.platform.storage.manifest import DatasetVersion
from neuralls.platform.storage.trained_model import CheckpointArchive, TrainedModelFiles
from neuralls.shared.device import ResourceUsage, ResourceUsageToken
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import AssignmentId, DatasetId

_MODULE = "neuralls.composition.assignments.training_batch"
DIGEST = parse_digest("sha256:" + "0" * 64)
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
    ],
    ids=["child-failed"],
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
        DatasetVersion(DatasetId("training"), DIGEST, DIGEST),
        MagicMock(spec=TrainedModelFiles),
        MagicMock(spec=CheckpointArchive),
        DatasetHold({}),
    )

    assert outcome == TrainingFailed(AssignmentId("net"), error)
