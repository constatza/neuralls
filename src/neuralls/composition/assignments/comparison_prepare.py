"""Prepare every system of a case: validate, resolve and describe."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from loguru import logger

from neuralls.composition.assignments.assembler import load_validated_case_config
from neuralls.composition.assignments.comparison_prepared import (
    PendingComparison,
    PreparedComparisonBatch,
    PreparedComparisonExecution,
    partition_pending,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
    existing_assignment_ids,
    neural_specs_from_assignments,
    require_rhs_source_kind,
)
from neuralls.composition.assignments.comparison_topology import ComparisonTopology
from neuralls.composition.assignments.job_loader import is_pod_recipe
from neuralls.composition.assignments.presentation_preflight import (
    compose_comparison_title,
    prepare_comparison_presentation,
)
from neuralls.composition.comparison.config_assembler import (
    resolve_comparison_config,
    resolve_dataset_dir,
)
from neuralls.composition.comparison.input_gate import (
    read_generation_timings,
    require_current_inputs,
)
from neuralls.composition.comparison.method_data_origin import (
    resolve_method_data_origin,
)
from neuralls.composition.comparison.models import (
    ComparisonEntryFailed,
    ComparisonOutcome,
    PlannedSystem,
    UndescribedComparison,
)
from neuralls.composition.comparison.plan import plan_comparisons
from neuralls.composition.comparison.result_keys import validate_unique_preconditioner_keys
from neuralls.composition.comparison.source_handlers import (
    ComparisonSourceSpec,
    validate_comparison_source,
)
from neuralls.composition.comparison.spec_consistency import validate_dataset_specs_consistent
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.composition.identity.comparison import (
    comparison_identity,
    preconditioner_identities,
)
from neuralls.composition.preconditioners.default_services import FS_FIT_DATA
from neuralls.composition.tracking.run_specs import (
    comparison_run,
)
from neuralls.domain.presentation.run_names import Untimed
from neuralls.domain.presentation.titles import (
    ComparisonScopePresentation,
)
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    ComparisonRegistryEntry,
)
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.tracking.run_names import run_name_text
from neuralls.shared.digest import Digest


def _undescribed_failure(entry: ComparisonRegistryEntry, exc: Exception) -> ComparisonOutcome:
    """The outcome of a comparison that failed before its methods and dataset were resolved."""
    logger.error("A comparison failed before it could be described: {}", exc)
    return ComparisonEntryFailed(
        comparison_id=entry.id, run=UndescribedComparison(), reason=str(exc)
    )


def matrix_scope(
    planned: PlannedSystem, context: ComparisonResolutionContext
) -> ComparisonScopePresentation:
    """The presentation of the matrix dataset a comparison runs on, from its manifest."""
    case_cfg = (
        context.master_cfg
        if context.master_cfg is not None
        else load_validated_case_config(context.case_config_path, context.settings)[0]
    )
    dataset_dir = resolve_dataset_dir(
        case_cfg,
        context.case_config_path.parent,
        planned.entry.matrix_dataset,
        context.settings,
    )
    return ComparisonScopePresentation(context.load_dataset(dataset_dir))


def prepare_comparison_entry(
    cfg: ComparisonConfig,
    planned: PlannedSystem,
    context: ComparisonResolutionContext,
) -> PendingComparison:
    """Validate and describe one entry. Opens no MLflow run.

    Method-child reuse is checked only after the complete batch is prepared,
    because a legacy per-system identity cannot prove stored method provenance.

    Args:
        cfg: Fully resolved ComparisonConfig with injected data paths and preconditioners.
        planned: The planned system, whose entry provides display name and method path.
        context: Shared preparation context (topology, case config, settings).

    Returns:
        A failure `ComparisonOutcome`, or a `PreparedComparisonExecution` ready for execution.
    """
    entry = planned.entry
    try:
        validate_comparison_sources(cfg)
    except (FileNotFoundError, ValueError) as exc:
        return _undescribed_failure(entry, exc)
    specs = cfg.preconditioners
    if not specs:
        return _undescribed_failure(entry, ValueError("The comparison has no preconditioners."))
    origins_by_method = {spec.name: resolve_method_data_origin(spec) for spec in specs}
    if len(origins_by_method) != len(specs):
        raise ValueError("method names must be unique")

    scope = matrix_scope(planned, context)
    presentation = prepare_comparison_presentation(
        specs,
        origins_by_method,
        scope,
        context.load_dataset,
        FS_SPLIT_STORE,
        fit_data=FS_FIT_DATA,
    )
    title = compose_comparison_title(entry.display_name, scope.dataset)
    run = comparison_run(planned, title, scope.dataset, cfg.notation_policy, Untimed())

    logger.info(
        "{}: building comparison identity, including matrix/dataset content.",
        run_name_text(run),
    )
    identity = comparison_identity(cfg, specs)
    logger.info("{}: built identity {}.", run_name_text(run), identity.key)
    return PreparedComparisonExecution(
        cfg=cfg,
        planned=planned,
        topology=context.topology,
        origins_by_method=origins_by_method,
        identity=identity,
        settings=context.settings,
        presentation=presentation,
        title=title,
    )


def validate_comparison_sources(cfg: ComparisonConfig) -> None:
    """Validate only the concrete input artifacts required by this workflow mode.

    Dispatches through the same `ComparisonSourceHandler` registry that
    resolves the inputs, so preflight validation and resolution can never
    disagree about which kinds are supported or which files a kind reads.
    """
    validate_comparison_source(
        ComparisonSourceSpec(
            matrix_path=Path(cfg.general.data.matrix_path),
            rhs_source_kind=require_rhs_source_kind(cfg),
            rhs_source_params=cfg.general.data.rhs_source_params or {},
        )
    )


def pod_fit_dataset_ids(
    master_cfg: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> list[str]:
    """Registry ids of the datasets the case's POD recipes are fitted on inside the comparison.

    A POD basis is fitted from its dataset at compare time, so that dataset must be as current
    as a matrix dataset: a stale one would be fitted silently.
    """
    return [
        entry.dataset_id
        for entry in master_cfg.assignments
        if is_pod_recipe(
            resolve_assignment_binding(master_cfg, config_dir, entry).job_config_path, settings
        )
    ]


def prepare_comparison_batch(
    master_cfg: CaseConfig,
    topology: ComparisonTopology,
    case_config_path: Path,
    settings: NeurallsSettings,
    timings: GenerationTimingStore,
) -> PreparedComparisonBatch:
    """Plan, resolve and presentation-validate every system of the case.

    Opens no MLflow run. `plan_comparisons` turns every `[[comparisons]]` and
    `[[comparison_sweeps]]` entry into concrete systems first, so each is
    resolved identically.

    A scientific presentation error (a dataset without provenance, two indistinguishable
    methods) propagates out of this function,
    so no MLflow run is opened and no method executes for a case that cannot be described.
    Likewise for a malformed generation timing in ``timings`` of a dataset a method's fit reads.

    Returns:
        The prepared batch: one outcome-or-prepared-execution per planned system, in plan order.
    """
    config_dir = case_config_path.parent
    split_records = require_current_inputs(
        master_cfg,
        config_dir,
        settings,
        [
            *(
                entry.matrix_dataset
                for entry in (*master_cfg.comparisons, *master_cfg.comparison_sweeps)
            ),
            *pod_fit_dataset_ids(master_cfg, config_dir, settings),
        ],
    )
    context = ComparisonResolutionContext(
        topology=topology,
        case_config_path=case_config_path,
        settings=settings,
        load_dataset=load_dataset_presentation,
        master_cfg=master_cfg,
    )
    pending: list[PendingComparison] = []
    planned_systems = plan_comparisons(master_cfg, config_dir, settings)
    for planned in planned_systems:
        cfg = _with_assignment_preconditioners(
            resolve_comparison_config(master_cfg, config_dir, planned, settings),
            master_cfg=master_cfg,
            config_dir=config_dir,
            settings=settings,
        )
        pending.append(prepare_comparison_entry(cfg, planned, context))
    validate_dataset_specs_consistent(planned_systems, _identities_by_entry_id(pending))
    generation_timings = read_generation_timings(
        (
            origin
            for execution in partition_pending(pending).executions
            for origin in execution.origins_by_method.values()
        ),
        timings,
    )
    return PreparedComparisonBatch(
        items=tuple(pending),
        planned=planned_systems,
        split_records=split_records,
        generation_timings=generation_timings,
    )


def _with_assignment_preconditioners(
    cfg: ComparisonConfig,
    *,
    master_cfg: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
) -> ComparisonConfig:
    """Append the auto-generated preconditioners of the assignments no explicit one claims."""
    auto_specs = neural_specs_from_assignments(
        master_cfg.assignments,
        existing_assignment_ids(cfg.preconditioners),
        cfg=master_cfg,
        config_dir=config_dir,
        settings=settings,
    )
    if auto_specs:
        cfg = replace(cfg, preconditioners=cfg.preconditioners + tuple(auto_specs))
    validate_unique_preconditioner_keys(cfg.preconditioners)
    return cfg


def _identities_by_entry_id(
    pending: Sequence[PendingComparison],
) -> dict[str, dict[str, Digest]]:
    """Identity of every preconditioner of every entry that will execute, by name."""
    return {
        p.entry.id: preconditioner_identities(p.specs)
        for p in partition_pending(pending).executions
    }
