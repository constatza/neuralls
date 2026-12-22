"""A prepared execution proves that its specs, origins and presentation describe one method set."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_schedule import (
    method_major_schedule,
)
from neuralls.composition.comparison.method_data_origin import InlineFit, NoFitData
from neuralls.composition.comparison.models import (
    MatrixRef,
    PlannedSystem,
)
from neuralls.domain.presentation.methods import (
    MethodPresentationCandidate,
    PreparedComparisonPresentation,
    StandaloneMethodPresentation,
    UnvalidatedComparisonPresentation,
)
from neuralls.domain.presentation.planner import prepare_presentations
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.domain.solver.models.provenance import SharedSingleMatrix
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.experiments import ComparisonRegistryEntry
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.types import MatrixId, PreconditionerName

type PlannedFactory = Callable[[str], PlannedSystem]
type ExecutionFactory = Callable[[PlannedSystem], PreparedComparisonExecution]


@pytest.fixture
def planned_system() -> PlannedFactory:
    def build(entry_id: str) -> PlannedSystem:
        return PlannedSystem(
            entry=ComparisonRegistryEntry(
                id=entry_id, matrix_dataset="ds", rhs_source={"kind": "gaussian"}
            ),
            matrix=MatrixRef(matrix_id=MatrixId(0), row=0),
            rhs_row=None,
            rhs_ordinal=0,
            provenance=SharedSingleMatrix(raw_matrix_index=0),
        )

    return build


@pytest.fixture
def jacobi_specs() -> list[PreconditionerConfig]:
    return [StandardPreconditionerConfig(type=PreconditionerType.JACOBI)]


@pytest.fixture
def execution(
    prepared_presentation: PreparedComparisonPresentation,
    jacobi_specs: list[PreconditionerConfig],
) -> ExecutionFactory:
    def build(planned: PlannedSystem) -> PreparedComparisonExecution:
        return PreparedComparisonExecution(
            cfg=MagicMock(preconditioners=tuple(jacobi_specs)),
            planned=planned,
            origins_by_method={"jacobi": NoFitData()},
            settings=MagicMock(),
            presentation=prepared_presentation,
        )

    return build


def test_execution_rejects_a_presentation_whose_methods_differ_from_the_specs(
    planned_system: PlannedFactory,
    execution: ExecutionFactory,
) -> None:
    """Origins match the specs, so only the presentation check can reject them."""
    prepared = execution(planned_system("a"))
    identity_only = [StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)]

    with pytest.raises(ValueError, match="differ from the specs"):
        replace(
            prepared,
            cfg=MagicMock(preconditioners=identity_only),
            origins_by_method={"identity": NoFitData()},
        )


def test_execution_rejects_an_origin_key_for_another_method(
    planned_system: PlannedFactory, execution: ExecutionFactory
) -> None:
    prepared = execution(planned_system("a"))

    with pytest.raises(ValueError, match="method origins must match"):
        replace(prepared, origins_by_method={"identity": NoFitData()})


def test_method_schedule_rejects_conflicting_origins_for_one_method(
    planned_system: PlannedFactory, execution: ExecutionFactory
) -> None:
    first = execution(planned_system("a"))
    second = replace(
        execution(planned_system("b")),
        origins_by_method={
            "jacobi": InlineFit(PODCoarseningConfig(dataset_dir=Path("virtual/fit")))
        },
    )

    with pytest.raises(ValueError, match="different data origins"):
        method_major_schedule((first, second))


def test_execution_rejects_specs_in_a_different_order_than_the_presentation(
    planned_system: PlannedFactory,
    execution: ExecutionFactory,
    dataset_presentation: DatasetPresentation,
) -> None:
    """Origins match the specs, so only the presentation check can reject the order."""
    cohort = prepare_presentations(
        UnvalidatedComparisonPresentation(
            methods=(
                MethodPresentationCandidate(
                    PreconditionerName("jacobi"),
                    StandaloneMethodPresentation(ScientificDescription("Jacobi")),
                ),
                MethodPresentationCandidate(
                    PreconditionerName("identity"),
                    StandaloneMethodPresentation(ScientificDescription("Identity")),
                ),
            ),
            scope=ComparisonScopePresentation(dataset_presentation),
        )
    )
    base = execution(planned_system("a"))
    swapped = [
        StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
        StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
    ]

    with pytest.raises(ValueError, match="differ from the specs"):
        replace(
            base,
            presentation=cohort,
            cfg=MagicMock(preconditioners=swapped),
            origins_by_method={"identity": NoFitData(), "jacobi": NoFitData()},
        )
