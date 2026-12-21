"""Assembly of ComparisonConfig from the case registry and its comparison baseline."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.comparison.models import PlannedSystem
from neuralls.domain.solver.models.config import (
    ComparisonData,
    ComparisonGeneral,
    SolverParams,
)
from neuralls.platform.config.loaders import load_data_config
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import (
    COMPARISON_BASELINE_TABLE,
    CaseConfig,
    CompareSettings,
)
from neuralls.platform.config.registry import resolve_dataset_source
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import ComparisonRhsSourceKind


def resolve_dataset_dir(
    case_cfg: CaseConfig,
    config_dir: Path,
    dataset_id: str,
    settings: NeurallsSettings,
) -> Path:
    """Resolve a ``[[datasets]]`` registry id into its concrete dataset directory.

    Shared by ``resolve_comparison_config`` and the comparison planner so both
    read the same dataset directory the same way, instead of re-deriving it.
    """
    data_cfg = load_data_config(resolve_dataset_source(case_cfg, config_dir, dataset_id), settings)
    return (
        Path(data_cfg.output.data_dir) / data_cfg.id
        if data_cfg.output.data_dir is not None
        else settings.processed_dir / data_cfg.id
    )


def _rhs_source_params(planned: PlannedSystem) -> dict[str, object]:
    """The source's own params, plus the held-out row the planner bound for a `dataset` source."""
    params = planned.entry.rhs_source.model_dump(exclude={"kind"})
    if planned.rhs_row is not None:
        params["sample_index"] = planned.rhs_row
    return params


def resolve_comparison_config(
    case_cfg: CaseConfig,
    config_dir: Path,
    planned: PlannedSystem,
    settings: NeurallsSettings,
) -> ComparisonConfig:
    """Resolve the system's matrix dataset directory, then bind it.

    The disk edge of `bind_comparison_config`: it reads the matrix dataset's config from
    the dataset registry.

    Raises:
        ValueError: If the case has no ``[comparison_baseline]`` table.
    """
    if case_cfg.compare is None:
        raise ValueError(
            f"Case config must define [{COMPARISON_BASELINE_TABLE}] to use the "
            "[[comparisons]] registry."
        )
    matrix_path = resolve_dataset_dir(case_cfg, config_dir, planned.entry.matrix_dataset, settings)
    return bind_comparison_config(
        case_cfg.compare,
        case_cfg.presentation.notation_policy(),
        planned,
        matrix_path=matrix_path,
    )


def bind_comparison_config(
    compare: CompareSettings,
    notation: NotationPolicy,
    planned: PlannedSystem,
    *,
    matrix_path: Path,
) -> ComparisonConfig:
    """Build a fully resolved ComparisonConfig from one planned system.

    Takes the case's compare settings and injects the matrix dataset path and the matrix
    row, RHS seed and RHS row the planner bound to this system. Reads no file.

    Args:
        compare: The case's compare settings.
        notation: The case's notation, which names the system's runs.
        planned: The planned system to resolve.
        matrix_path: Directory of the matrix dataset the system runs on.

    Returns:
        Fully materialised ``ComparisonConfig`` with injected paths.
    """
    entry = planned.entry

    params = SolverParams(
        rtol=compare.rtol,
        atol=compare.atol,
        max_iterations=compare.max_iterations,
        stopping_criterion=compare.stopping_criterion,
        m_max=compare.m_max,
        timing=compare.timing,
        fit_device=compare.fit_device,
    )

    return ComparisonConfig(
        general=ComparisonGeneral(
            params=params,
            data=ComparisonData(
                matrix_path=matrix_path,
                rhs_path=None,
                matrix_index=planned.matrix.row,
                system_scaling=compare.system_scaling,
                rhs_scaling=compare.rhs_scaling,
                require_non_residual_rhs=entry.require_non_residual_rhs,
                selection_seed=entry.seed,
                rhs_source_kind=ComparisonRhsSourceKind(entry.rhs_source.kind),
                rhs_source_params=_rhs_source_params(planned),
            ),
        ),
        preconditioners=tuple(compare.preconditioners),
        notation_policy=notation,
    )
