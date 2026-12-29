"""Prepare every system of a compare unit: validate, resolve and describe."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from neuralls.composition.assignments.compare_inputs import MethodSources, evaluation_dataset_dirs
from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonBatch,
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
    require_rhs_source_kind,
)
from neuralls.composition.assignments.presentation_preflight import (
    prepare_comparison_presentation,
)
from neuralls.composition.comparison._method_fit import require_reachable_rank
from neuralls.composition.comparison.config_assembler import (
    resolve_comparison_config,
    resolve_dataset_dir,
)
from neuralls.composition.comparison.member_separation import require_disjoint_members
from neuralls.composition.comparison.models import PlannedSystem
from neuralls.composition.comparison.plan import plan_comparisons
from neuralls.composition.comparison.source_handlers import (
    ComparisonSourceSpec,
    validate_comparison_source,
)
from neuralls.composition.comparison.trained_methods import RunnableMethod, resolve_method
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.preconditioners.default_services import FS_FIT_DATA
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.storage.matrix_members import read_matrix_members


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
    methods: tuple[RunnableMethod, ...],
    planned: PlannedSystem,
    context: ComparisonResolutionContext,
) -> PreparedComparisonExecution:
    """Validate, resolve and describe one planned system.

    Args:
        cfg: ComparisonConfig with injected data paths.
        methods: The unit's methods, resolved.
        planned: The planned system.
        context: Shared preparation context (case config, settings).

    Raises:
        FileNotFoundError: An input the system reads does not exist.
        ValueError: An input the system reads does not fit it.
    """
    validate_comparison_sources(cfg)
    cfg = replace(cfg, preconditioners=tuple(method.config for method in methods))
    specs = cfg.preconditioners
    origins_by_method = {method.config.name: method.origin for method in methods}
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


def prepare_comparison_batch(
    unit: CaseConfig, unit_path: Path, settings: NeurallsSettings, sources: MethodSources
) -> PreparedComparisonBatch:
    """Plan and resolve every system of the unit, and resolve its methods once for all of them.

    Its datasets are held by the caller (`hold_datasets`), so each is finished, described and
    split. Any error (an input that does not fit, a POD rank above its fit rows, a method fitted
    on a matrix another dataset holds out for it) propagates before the method executes.

    Args:
        unit: The compare unit.
        unit_path: Where the unit lies; its directory anchors the unit's registry paths.
        settings: Runtime settings.
        sources: The unit's methods with what each is built from (`method_sources`).

    Returns:
        The prepared batch: one prepared execution per planned system, in plan order.

    Raises:
        StaleFitRecordError: A trained model's fit record is not of its current dataset.
        PODRankAboveFitRowsError: A POD rank exceeds the rows its fit reads.
        FitOnHeldOutMembersError: A method is fitted on a matrix that another dataset, one its
            systems are drawn from, holds out.
        MissingMatrixMembersError: A dataset was built before its members were recorded.
        StaleMatrixMembersError: A dataset's members are of another split than its pinned one.
        Every error of `plan_comparisons` and `prepare_comparison_entry`.
    """
    config_dir = unit_path.parent
    methods = tuple(resolve_method(spec.config, source) for spec, source in sources)
    for method in methods:
        require_reachable_rank(method.config, FS_SPLIT_STORE)
    evaluated = evaluation_dataset_dirs(unit, config_dir, settings)
    for spec, source in sources:
        require_disjoint_members(spec.config, source, evaluated, read_matrix_members)
    context = ComparisonResolutionContext(
        case_config_path=unit_path,
        settings=settings,
        load_dataset=load_dataset_presentation,
        case_cfg=unit,
    )
    return PreparedComparisonBatch(
        items=tuple(
            prepare_comparison_entry(
                resolve_comparison_config(unit, config_dir, planned, settings),
                methods,
                planned,
                context,
            )
            for planned in plan_comparisons(unit, config_dir, settings)
        )
    )
