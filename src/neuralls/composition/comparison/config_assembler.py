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
    CaseConfig,
    ComparisonBaseline,
)
from neuralls.platform.config.registry import resolve_dataset_source
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.types import ComparisonRhsSourceKind, PreconditionerName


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
    """
    matrix_path = resolve_dataset_dir(case_cfg, config_dir, planned.entry.matrix_dataset, settings)
    return bind_comparison_config(case_cfg, planned, matrix_path=matrix_path)


def bind_comparison_config(
    case_cfg: CaseConfig,
    planned: PlannedSystem,
    *,
    matrix_path: Path,
) -> ComparisonConfig:
    """Build a fully resolved ComparisonConfig from one planned system.

    Takes ``[comparison_baseline]`` and injects the matrix dataset path and the matrix
    row, RHS seed and RHS row the planner bound to this system. Reads no file.

    Args:
        case_cfg: Top-level case configuration.
        planned: The planned system to resolve.
        matrix_path: Directory of the matrix dataset the system runs on.

    Returns:
        Fully materialised ``ComparisonConfig`` with injected paths.

    Raises:
        ValueError: If the case comparison baseline is missing.
    """
    entry = planned.entry
    baseline: ComparisonBaseline | None = case_cfg.comparison_baseline
    if baseline is None:
        raise ValueError(
            "Case config must define [comparison_baseline] to use the [[comparisons]] registry."
        )

    params = SolverParams(
        rtol=baseline.rtol,
        atol=baseline.atol,
        max_iterations=baseline.max_iterations,
        stopping_criterion=baseline.stopping_criterion,
        m_max=baseline.m_max,
        timing=baseline.timing,
        fit_device=baseline.fit_device,
    )

    return ComparisonConfig(
        general=ComparisonGeneral(
            params=params,
            data=ComparisonData(
                matrix_path=matrix_path,
                rhs_path=None,
                matrix_index=planned.matrix.row,
                system_scaling=baseline.system_scaling,
                rhs_scaling=baseline.rhs_scaling,
                require_non_residual_rhs=entry.require_non_residual_rhs,
                selection_seed=entry.seed,
                rhs_source_kind=ComparisonRhsSourceKind(entry.rhs_source.kind),
                rhs_source_params=_rhs_source_params(planned),
            ),
            reference_preconditioner=(
                None
                if baseline.reference_preconditioner is None
                else PreconditionerName(baseline.reference_preconditioner)
            ),
        ),
        preconditioners=tuple(baseline.preconditioners),
        notation_policy=baseline.presentation.notation_policy(),
    )
