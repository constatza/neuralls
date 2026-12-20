"""Legacy diagnostics retain setup timing copied from the canonical event."""

from __future__ import annotations

from neuralls.composition.assignments.comparison_execute import (
    project_setup_measurements,
)
from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
)
from neuralls.domain.presentation.methods import ExecutedMethod
from neuralls.domain.solver.models.benchmark_events import (
    MatrixSetupEvent,
    MeasuredPeakMemory,
    SetupCompleted,
    SystemTag,
)
from neuralls.domain.solver.models.cost import NO_OFFLINE_COST
from neuralls.shared.types import (
    ComputeDevice,
    DatasetId,
    MatrixId,
    NoFitDataEvidence,
    SetupEventId,
    SystemId,
)
from tests.presentation_support import PreparedMethodFactory
from tests.recipe_support import GAUSSIAN
from tests.workflows.comparison_support import (
    identity_cg_result,
)


def test_compatibility_projection_carries_canonical_setup_measurement(
    prepared_method: PreparedMethodFactory,
) -> None:
    """Legacy diagnostics retain setup timing copied from the canonical event."""
    tag = SystemTag(
        dataset=DatasetId("dataset"),
        recipe=GAUSSIAN,
        matrix_id=MatrixId(3),
        rhs_ordinal=0,
        system_id=SystemId("system-3-0"),
    )
    workload = CompletedMethodWorkload(
        method="identity",
        planned=(tag,),
        setup_events=(
            MatrixSetupEvent(
                event_id=SetupEventId("identity:dataset:3"),
                dataset=tag.dataset,
                matrix_id=tag.matrix_id,
                method="identity",
                setup_s=1.25,
                samples_s=(1.0, 1.25, 1.5),
                peak_memory=MeasuredPeakMemory(128),
                outcome=SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
                setup_device=ComputeDevice.CPU,
            ),
        ),
        solve_attempts=(),
        diagnostics=(),
        offline_cost=NO_OFFLINE_COST,
        workload_peak_memory=MeasuredPeakMemory(128),
        config_digest="sha256:" + "0" * 64,
        method_config={"name": "identity"},
        data_evidence=NoFitDataEvidence(),
        presentation=ExecutedMethod(prepared_method("identity"), ()),
    )
    projected = project_setup_measurements(
        workload,
        str(tag.system_id),
        identity_cg_result(),
    )

    assert projected.setup_cost == 1.25
    assert projected.setup_time_samples == (1.0, 1.25, 1.5)
    assert projected.setup_peak_memory_bytes == 128
