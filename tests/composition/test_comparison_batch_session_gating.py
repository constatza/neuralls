"""run_comparison_batch must never open an MLflow session parent run unless at
least one [[comparisons]] entry genuinely needs execution: neither when every entry
is a cache hit, nor in the mixed case of one cache hit alongside one entry that needs
real execution.
"""

from __future__ import annotations

import contextlib
from unittest.mock import patch

import pytest

from neuralls.composition.assignments.comparison_batch import (
    run_loaded_comparison_batch,
)
from neuralls.composition.assignments.comparison_prepared import (
    PendingComparison,
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
    ResolvedComparisonSpecs,
)
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.composition.comparison.models import (
    ComparisonParams,
    ComparisonReused,
    PlannedSystem,
)
from neuralls.domain.identity import StageIdentity
from neuralls.domain.presentation.methods import PreparedComparisonPresentation
from neuralls.domain.presentation.run_names import NamedRun
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.digest import canonical_digest
from neuralls.shared.workflow_failures import (
    ComparisonBatchFailureContext,
    ComparisonBatchPhase,
)
from tests.comparison_support import (
    VIRTUAL_CASE,
    in_memory_case,
    mock_cfg,
    virtual_settings,
)
from tests.fakes.comparison_runs import RecordingTrackingServices
from tests.fakes.generation_timings import InMemoryGenerationTimingStore


@pytest.mark.usefixtures("stub_input_gate", "stub_planning", "stub_setup_tracking")
def test_run_comparison_batch_opens_no_run_when_every_entry_is_a_cache_hit(
    comparison_run: NamedRun,
    fake_tracking: RecordingTrackingServices,
) -> None:
    case = in_memory_case(with_comparisons=True)

    def _fake_prepare_entry(
        cfg: object,
        planned: PlannedSystem,
        context: object,
        *,
        force: bool = False,
    ) -> ComparisonReused:
        return ComparisonReused(
            comparison_id=planned.entry.id,
            run=comparison_run,
        )

    with (
        patch(
            "neuralls.composition.assignments.comparison_prepare.prepare_comparison_entry",
            side_effect=_fake_prepare_entry,
        ) as mock_prepare,
        patch(
            "neuralls.composition.assignments.comparison_prepare.resolve_comparison_config",
            return_value=mock_cfg(),
        ),
    ):
        outcomes = run_loaded_comparison_batch(
            case,
            VIRTUAL_CASE,
            ComparisonParams(),
            virtual_settings(),
            tracking=fake_tracking,
            timings=InMemoryGenerationTimingStore(),
        )

    assert all(isinstance(outcome, ComparisonReused) for outcome in outcomes)
    assert [outcome.comparison_id for outcome in outcomes] == ["a", "b"]
    assert [call.args[1].entry.id for call in mock_prepare.call_args_list] == ["a", "b"]
    assert fake_tracking.runs.sessions == []


@pytest.mark.usefixtures("stub_input_gate", "stub_planning", "stub_setup_tracking")
def test_run_comparison_batch_opens_a_run_when_one_entry_needs_execution(
    prepared_presentation: PreparedComparisonPresentation,
    comparison_run: NamedRun,
    fake_tracking: RecordingTrackingServices,
) -> None:
    case = in_memory_case(with_comparisons=True)

    def _fake_prepare_entry(
        cfg: object,
        planned: PlannedSystem,
        context: ComparisonResolutionContext,
        *,
        force: bool = False,
    ) -> PendingComparison:
        if planned.entry.id == "a":
            return ComparisonReused(
                comparison_id=planned.entry.id,
                run=comparison_run,
            )
        return PreparedComparisonExecution(
            cfg=cfg,
            planned=planned,
            topology=context.topology,
            cleanup=contextlib.ExitStack(),
            resolved=ResolvedComparisonSpecs(
                specs=[StandardPreconditionerConfig(type=PreconditionerType.JACOBI)],
                warnings=(),
                checkpoint_digests={},
            ),
            origins_by_method={"jacobi": NoFitData()},
            training_run_costs={},
            identity=StageIdentity.build(
                "comparison", {"entry": canonical_digest(planned.entry.id)}
            ),
            settings=context.settings,
            presentation=prepared_presentation,
            title=prepared_presentation.scope,
        )

    with (
        patch(
            "neuralls.composition.assignments.comparison_prepare.prepare_comparison_entry",
            side_effect=_fake_prepare_entry,
        ),
        patch(
            "neuralls.composition.assignments.comparison_prepare.resolve_comparison_config",
            return_value=mock_cfg(),
        ),
        patch(
            "neuralls.composition.assignments.comparison_batch.has_complete_reusable_session",
            return_value=False,
        ),
        patch(
            "neuralls.composition.assignments.comparison_batch.execute_all",
            return_value=(),
        ),
        patch(
            "neuralls.composition.assignments.comparison_batch.outcomes_from_workloads",
            return_value=[
                ComparisonReused(comparison_id="a", run=comparison_run),
                ComparisonReused(comparison_id="b", run=comparison_run),
            ],
        ),
    ):
        outcomes = run_loaded_comparison_batch(
            case,
            VIRTUAL_CASE,
            ComparisonParams(),
            virtual_settings(),
            tracking=fake_tracking,
            timings=InMemoryGenerationTimingStore(),
        )

    assert [outcome.comparison_id for outcome in outcomes] == ["a", "b"]
    assert len(fake_tracking.runs.sessions) == 1


@pytest.mark.usefixtures("stub_input_gate", "stub_planning", "stub_setup_tracking")
def test_run_comparison_batch_records_and_reraises_blocking_execution_failure(
    prepared_presentation: PreparedComparisonPresentation,
    fake_tracking: RecordingTrackingServices,
) -> None:
    case = in_memory_case(with_comparisons=True)
    original = RuntimeError("injected method failure")

    def prepare(
        cfg: object,
        planned: PlannedSystem,
        context: ComparisonResolutionContext,
        *,
        force: bool = False,
    ) -> PreparedComparisonExecution:
        del force
        return PreparedComparisonExecution(
            cfg=cfg,
            planned=planned,
            topology=context.topology,
            cleanup=contextlib.ExitStack(),
            resolved=ResolvedComparisonSpecs(
                specs=[StandardPreconditionerConfig(type=PreconditionerType.JACOBI)],
                warnings=(),
                checkpoint_digests={},
            ),
            origins_by_method={"jacobi": NoFitData()},
            training_run_costs={},
            identity=StageIdentity.build(
                "comparison", {"entry": canonical_digest(planned.entry.id)}
            ),
            settings=context.settings,
            presentation=prepared_presentation,
            title=prepared_presentation.scope,
        )

    with (
        patch(
            "neuralls.composition.assignments.comparison_prepare.prepare_comparison_entry",
            side_effect=prepare,
        ),
        patch(
            "neuralls.composition.assignments.comparison_prepare.resolve_comparison_config",
            return_value=mock_cfg(),
        ),
        patch(
            "neuralls.composition.assignments.comparison_batch.has_complete_reusable_session",
            return_value=False,
        ),
        patch(
            "neuralls.composition.assignments.comparison_batch.execute_all",
            side_effect=original,
        ),
        pytest.raises(RuntimeError) as raised,
    ):
        run_loaded_comparison_batch(
            case,
            VIRTUAL_CASE,
            ComparisonParams(),
            virtual_settings(),
            tracking=fake_tracking,
            timings=InMemoryGenerationTimingStore(),
        )

    assert raised.value is original
    [session] = fake_tracking.runs.sessions
    assert session.failures.recorded == [
        (
            ComparisonBatchFailureContext(
                phase=ComparisonBatchPhase.METHOD_WORKLOADS,
                case_config_path=VIRTUAL_CASE.path,
            ),
            original,
        )
    ]
