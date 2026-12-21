"""The typed inputs a report draws from, rebuilt from a compare session's stored artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from neuralls.domain.benchmarking.selection import ReferenceSelection, resolve_reference_selection
from neuralls.domain.presentation.methods import ExecutedMethod
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.benchmark_events import (
    MatrixSetupEvent,
    SolveAttempt,
    SystemTag,
)
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.models.plot_style import PreconditionerPlotStyle
from neuralls.domain.solver.reporting.event_frames import (
    CONVERGENCE_SCHEMA,
    build_planned_systems_frame,
    decode_setup_frame,
    decode_solve_frame,
)
from neuralls.domain.solver.reporting.observations import MethodFrames, observations_of_methods
from neuralls.platform.config.models.preconditioner_family import (
    pod_color_key,
    preconditioner_family,
)
from neuralls.platform.reporting.stored_benchmark import StoredBenchmark, StoredMethod
from neuralls.shared.types import DatasetId, PreconditionerName, RunId, SystemId


@dataclass(frozen=True, slots=True)
class ReportedMethod:
    """One method's events and presentation as the report levels consume them."""

    method: PreconditionerName
    run_id: RunId
    config_digest: str
    planned: tuple[SystemTag, ...]
    setup_events: tuple[MatrixSetupEvent, ...]
    solve_attempts: tuple[SolveAttempt, ...]
    presentation: ExecutedMethod
    plot_styles: Mapping[str, PreconditionerPlotStyle]


@dataclass(frozen=True, slots=True)
class ReportInputs:
    """Everything a report needs from one compare session."""

    stored: StoredBenchmark
    methods: tuple[ReportedMethod, ...]
    datasets: Mapping[DatasetId, DatasetPresentation]
    references: Mapping[SystemId, ReferenceSelection]
    solver_contexts: Mapping[SystemId, SolverTimingContext]
    convergence: pl.DataFrame
    observations: pl.DataFrame


def _reported_method(stored: StoredMethod) -> ReportedMethod:
    return ReportedMethod(
        method=stored.name,
        run_id=stored.run_id,
        config_digest=stored.config_digest,
        planned=tuple(system.tag for system in stored.systems),
        setup_events=decode_setup_frame(stored.setup_events),
        solve_attempts=decode_solve_frame(stored.solve_attempts),
        presentation=stored.presentation,
        plot_styles={
            str(stored.name): PreconditionerPlotStyle(
                presentation=stored.presentation.prepared,
                family=preconditioner_family(stored.config),
                color_key=pod_color_key(stored.config),
            )
        },
    )


def concat_convergence(methods: Sequence[StoredMethod]) -> pl.DataFrame:
    """The convergence rows of every stored method as one table."""
    frames = [method.convergence for method in methods]
    return pl.concat(frames) if frames else pl.DataFrame(schema=CONVERGENCE_SCHEMA)


def observation_view(methods: Sequence[StoredMethod]) -> pl.DataFrame:
    """The observation view of every stored method.

    The planned-systems frame is rebuilt from the validated provenance, which holds the
    solver tolerances the stopping threshold of each system needs.
    """
    return observations_of_methods(
        {
            method.name: MethodFrames(
                planned_systems=build_planned_systems_frame(method.systems),
                setup_events=method.setup_events,
                solve_attempts=method.solve_attempts,
                convergence=method.convergence,
            )
            for method in methods
        }
    )


def system_references(
    stored: StoredBenchmark, reference: PreconditionerName | None
) -> dict[SystemId, ReferenceSelection]:
    """The configured reference's state on each system, from the methods stored for it.

    The session holds only finished methods, so a reference that was never compared or whose
    method failed has no result for a system and is unavailable there.
    """
    compared: dict[SystemId, set[PreconditionerName]] = {}
    for method in stored.methods:
        for system in method.systems:
            compared.setdefault(system.tag.system_id, set()).add(method.name)
    return {
        system_id: resolve_reference_selection(reference, methods)
        for system_id, methods in compared.items()
    }


def report_inputs(stored: StoredBenchmark, reference: PreconditionerName | None) -> ReportInputs:
    """Rebuild typed events and solver contexts from a validated stored benchmark.

    ``reference`` is the report's configured reference, resolved here per system.
    """
    systems = [system for method in stored.methods for system in method.systems]
    return ReportInputs(
        stored=stored,
        methods=tuple(_reported_method(method) for method in stored.methods),
        datasets=stored.datasets,
        references=system_references(stored, reference),
        solver_contexts={system.tag.system_id: system.solver for system in systems},
        convergence=concat_convergence(stored.methods),
        observations=observation_view(stored.methods),
    )
