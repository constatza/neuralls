"""Prepare every system of a compare unit: validate, resolve and describe."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from neuralls.composition.assignments.case_models import case_trained_models
from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonBatch,
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
    existing_assignment_ids,
    neural_specs_from_assignments,
    require_rhs_source_kind,
)
from neuralls.composition.assignments.job_loader import is_pod_recipe
from neuralls.composition.assignments.presentation_preflight import (
    prepare_comparison_presentation,
)
from neuralls.composition.comparison._method_fit import require_reachable_rank
from neuralls.composition.comparison.config_assembler import (
    resolve_comparison_config,
    resolve_dataset_dir,
)
from neuralls.composition.comparison.input_gate import require_current_inputs
from neuralls.composition.comparison.method_data_origin import method_data_source
from neuralls.composition.comparison.models import PlannedSystem
from neuralls.composition.comparison.plan import plan_comparisons
from neuralls.composition.comparison.result_keys import validate_unique_preconditioner_keys
from neuralls.composition.comparison.source_handlers import (
    ComparisonSourceSpec,
    validate_comparison_source,
)
from neuralls.composition.comparison.trained_methods import resolve_method
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.preconditioners.default_services import FS_FIT_DATA
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.storage.trained_model import TrainedModels


def matrix_scope(
    planned: PlannedSystem, context: ComparisonResolutionContext
) -> ComparisonScopePresentation:
    """The presentation of the matrix dataset a comparison runs on, from its manifest."""
    dataset_dir = resolve_dataset_dir(
        context.case_cfg,
        context.case_config_path.parent,
        planned.entry.matrix_dataset,
        context.settings,
    )
    return ComparisonScopePresentation(context.load_dataset(dataset_dir))


def prepare_comparison_entry(
    cfg: ComparisonConfig,
    planned: PlannedSystem,
    context: ComparisonResolutionContext,
) -> PreparedComparisonExecution:
    """Validate, resolve and describe one planned system.

    Each method loading trained models is given their checkpoints and extra inputs from their
    files (`resolve_method`), so the config it runs and records is the one the report expects.

    Args:
        cfg: ComparisonConfig with injected data paths and the declared preconditioners.
        planned: The planned system.
        context: Shared preparation context (case config, settings, trained models).

    Raises:
        FileNotFoundError: An input the system reads does not exist.
        StaleFitRecordError: A trained model's fit record is not of its current dataset.
        ValueError: An input the system reads does not fit it, or the system has no method.
    """
    validate_comparison_sources(cfg)
    if not cfg.preconditioners:
        raise ValueError(f"Comparison '{planned.entry.id}' has no preconditioners.")
    methods = tuple(
        resolve_method(spec, method_data_source(spec, context.trained))
        for spec in cfg.preconditioners
    )
    cfg = replace(cfg, preconditioners=tuple(method.config for method in methods))
    specs = cfg.preconditioners
    origins_by_method = {method.config.name: method.origin for method in methods}
    if len(origins_by_method) != len(specs):
        raise ValueError("method names must be unique")
    presentation = prepare_comparison_presentation(
        specs,
        origins_by_method,
        matrix_scope(planned, context),
        context.load_dataset,
        FS_SPLIT_STORE,
        fit_data=FS_FIT_DATA,
    )
    return PreparedComparisonExecution(
        cfg=cfg,
        planned=planned,
        origins_by_method=origins_by_method,
        settings=context.settings,
        presentation=presentation,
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
    case_config_path: Path,
    settings: NeurallsSettings,
    models: TrainedModels,
) -> PreparedComparisonBatch:
    """Plan, resolve and presentation-validate every system of the unit.

    ``models`` is where the trained models of the unit's case config lie.

    `plan_comparisons` turns every `[[comparisons]]` and `[[comparison_sweeps]]` entry into
    concrete systems first, so each is resolved identically. Any error (a dataset not
    generated, an input that does not fit, a dataset without provenance, two
    indistinguishable methods, a POD rank above its fit rows) propagates before any method executes.

    Returns:
        The prepared batch: one prepared execution per planned system, in plan order.
    """
    config_dir = case_config_path.parent
    require_current_inputs(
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
        case_config_path=case_config_path,
        settings=settings,
        load_dataset=load_dataset_presentation,
        case_cfg=master_cfg,
        trained=case_trained_models(master_cfg, config_dir, settings, models),
    )
    items = tuple(
        prepare_comparison_entry(
            with_assignment_preconditioners(
                resolve_comparison_config(master_cfg, config_dir, planned, settings),
                master_cfg=master_cfg,
                config_dir=config_dir,
                settings=settings,
            ),
            planned,
            context,
        )
        for planned in plan_comparisons(master_cfg, config_dir, settings)
    )
    for method in dict.fromkeys(spec for item in items for spec in item.cfg.preconditioners):
        require_reachable_rank(method, FS_SPLIT_STORE)
    return PreparedComparisonBatch(items=items)


def with_assignment_preconditioners(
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
