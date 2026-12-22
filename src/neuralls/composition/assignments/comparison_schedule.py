"""Group executable systems into the method -> matrix -> RHS schedule and load their inputs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from neuralls.composition.assignments.comparison_prepared import PreparedComparisonExecution
from neuralls.composition.assignments.comparison_resolution import (
    require_rhs_source_kind,
)
from neuralls.composition.comparison._input_resolution import resolve_comparison_input
from neuralls.composition.comparison._linear_system import prepare_resolved_linear_system
from neuralls.composition.comparison._preconditioner_setup import (
    matrix_key,
)
from neuralls.composition.comparison.method_data_origin import MethodDataOrigin
from neuralls.composition.comparison.models import (
    LinearSystem,
    MatrixWorkload,
    MatrixWorkloadMember,
    ResolvedMethod,
)
from neuralls.composition.comparison.recipes import system_tag
from neuralls.shared.types import (
    DatasetId,
    MatrixId,
)

type MatrixKey = tuple[DatasetId, MatrixId]
type MatrixGroup = tuple[MatrixKey, tuple[PreparedComparisonExecution, ...]]
"""One matrix and its executions, in RHS order."""
type MethodSchedule = tuple[tuple[ResolvedMethod, tuple[MatrixGroup, ...]], ...]
"""Executable systems grouped as method -> matrix -> ordered RHS members."""


def _matrix_of(prepared: PreparedComparisonExecution) -> MatrixKey:
    return DatasetId(prepared.entry.matrix_dataset), matrix_key(prepared.planned)


def method_major_schedule(items: Sequence[PreparedComparisonExecution]) -> MethodSchedule:
    """Group executable systems as method -> matrix -> ordered RHS members, by method name.

    A case's methods have distinct names (`compare_units` refuses two of one name), so one
    name is one config; every system must solve with the same methods, each with one data
    origin and one matrix and solver semantics.
    """
    methods: dict[str, ResolvedMethod] = {}
    origins_by_name: dict[str, MethodDataOrigin] = {}
    semantics_by_name: dict[str, tuple[object, ...]] = {}
    expected_method_names: frozenset[str] | None = None
    grouped: dict[str, dict[MatrixKey, list[PreparedComparisonExecution]]] = {}
    for item in items:
        method_names = frozenset(config.name for config in item.specs)
        if expected_method_names is None:
            expected_method_names = method_names
        elif method_names != expected_method_names:
            raise ValueError(
                "comparison entries have different method membership; "
                "method-major workloads require the same methods for every planned RHS"
            )
        for config in item.specs:
            origin = item.origins_by_method[config.name]
            previous_origin = origins_by_name.setdefault(config.name, origin)
            if previous_origin != origin:
                raise ValueError(
                    f"method {config.name!r} has different data origins "
                    "within one comparison workload"
                )
            data = item.cfg.general.data
            semantics = (data.system_scaling, data.rhs_scaling, item.cfg.general.params)
            previous_semantics = semantics_by_name.setdefault(config.name, semantics)
            if previous_semantics != semantics:
                raise ValueError(
                    f"method {config.name!r} has incompatible matrix/solver semantics "
                    "within one comparison workload"
                )
            methods.setdefault(config.name, ResolvedMethod(config))
            grouped.setdefault(config.name, {}).setdefault(_matrix_of(item), []).append(item)
    return tuple(
        (
            method,
            tuple((matrix, tuple(systems)) for matrix, systems in grouped[name].items()),
        )
        for name, method in methods.items()
    )


def _load_linear_system(prepared: PreparedComparisonExecution) -> LinearSystem:
    """Resolve and prepare the one linear system a prepared execution solves."""
    data = prepared.cfg.general.data
    resolved = resolve_comparison_input(
        matrix_path=Path(data.matrix_path),
        matrix_dataset_id=prepared.entry.matrix_dataset,
        matrix_index=data.matrix_index,
        matrix_provenance=prepared.planned.provenance,
        require_non_residual_rhs=data.require_non_residual_rhs,
        seed=data.selection_seed,
        rhs_source_kind=require_rhs_source_kind(prepared.cfg),
        rhs_source_params=data.rhs_source_params,
    )
    return prepare_resolved_linear_system(resolved, data.system_scaling, data.rhs_scaling)


def _load_one_matrix_workload(
    dataset: DatasetId,
    matrix_id: MatrixId,
    systems: tuple[PreparedComparisonExecution, ...],
) -> MatrixWorkload:
    """Build one bundle in a helper scope so producer temporaries die before the next load."""
    first_prepared = systems[0]
    first_data = first_prepared.cfg.general.data
    first_system = _load_linear_system(first_prepared)
    members = [
        MatrixWorkloadMember(
            tag=system_tag(first_prepared.planned),
            rhs=first_system.rhs.numpy(),
        )
    ]
    for prepared in systems[1:]:
        members.append(
            MatrixWorkloadMember(
                tag=system_tag(prepared.planned),
                rhs=_load_linear_system(prepared).rhs.numpy(),
            )
        )
    return MatrixWorkload(
        dataset=dataset,
        matrix_id=matrix_id,
        matrix=first_system.matrix,
        matrix_path=Path(first_data.matrix_path),
        matrix_index=first_data.matrix_index,
        members=tuple(members),
    )


def load_matrix_workloads(matrices: Sequence[MatrixGroup]) -> Iterator[MatrixWorkload]:
    """Yield one method matrix/RHS bundle at a time before online timing begins."""
    for (dataset, matrix_id), systems in matrices:
        yield _load_one_matrix_workload(dataset, matrix_id, systems)
