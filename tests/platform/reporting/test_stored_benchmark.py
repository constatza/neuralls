"""A report's completed methods, read from their result directories and joined into one benchmark."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
from tests.environment_support import MEASURED_AT, SESSION_ENVIRONMENT, SESSION_MACHINE
from tests.presentation_support import pod_spec
from tests.provenance_support import (
    SOLVER_CONTEXT,
    UNSCALED_CONTEXT,
    datasets_for,
    provenance_for,
    workload_summary,
)

from neuralls.composition.comparison.models import CompletedMethodWorkload
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.cost import (
    FitFolds,
    GenerationCost,
    InlineFitStage,
    Known,
    NotApplicable,
    OfflineStages,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    PreconditionerType,
)
from neuralls.platform.reporting.benchmark_events import method_config_digest
from neuralls.platform.reporting.result_directory import FileBenchmarkMethodSink, ResultSource
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    MachineMismatchError,
    NoCompletedMethodError,
    PlannedSystemsMismatchError,
    ReadCompleted,
    ResultDirectory,
    read_result_directory,
    read_stored_benchmark,
)
from neuralls.shared.runtime_environment import (
    CleanRevision,
    MachineEnvironment,
    RuntimeEnvironment,
)
from neuralls.shared.types import CostProvenance, DatasetId, PreconditionerName

RESULT_DIGEST = "sha256:" + "d" * 64
NOT_APPLICABLE = NotApplicable()
"""A stage the fixture method does not have."""

type ReadMethod = Callable[..., ReadCompleted]


@pytest.fixture
def write_result(
    tmp_path: Path,
    method_workload: Callable[..., CompletedMethodWorkload],
    dataset_presentation: DatasetPresentation,
) -> Callable[..., CompletedMethodWorkload]:
    """Write a complete result directory under ``tmp_path / directory`` as compare does."""

    def write(
        kind: PreconditionerType | PreconditionerConfig,
        directory: str,
        *,
        dataset: DatasetPresentation = dataset_presentation,
        context: SolverTimingContext = SOLVER_CONTEXT,
        environment: RuntimeEnvironment = SESSION_ENVIRONMENT,
        fit: InlineFitStage = NOT_APPLICABLE,
    ) -> CompletedMethodWorkload:
        workload = method_workload(kind, fit=fit)
        workload = replace(workload, config_digest=method_config_digest(workload.method_config))
        FileBenchmarkMethodSink(
            directory=tmp_path / directory,
            datasets=datasets_for(workload.planned, dataset),
            solver_contexts={tag.system_id: context for tag in workload.planned},
            environment=environment,
            measured_at=MEASURED_AT,
        ).record_method(workload, workload_summary(workload))
        return workload

    return write


@pytest.fixture
def read_back(tmp_path: Path) -> Callable[..., ReadCompleted]:
    """Read ``tmp_path / directory`` as the report reads a completed result."""

    def read(directory: str, *, generation: GenerationCost = NOT_APPLICABLE) -> ReadCompleted:
        match read_result_directory(ResultDirectory(tmp_path / directory)):
            case CompletedResult() as completed:
                return ReadCompleted(
                    completed,
                    PurePosixPath("results/case/config", directory),
                    RESULT_DIGEST,
                    generation,
                )
            case failed:
                pytest.fail(f"expected a completed result in {directory}, read {failed}")

    return read


@pytest.fixture
def read_method(
    write_result: Callable[..., CompletedMethodWorkload],
    read_back: Callable[..., ReadCompleted],
) -> ReadMethod:
    """Write a method's result directory and read it back."""

    def write_and_read(
        kind: PreconditionerType | PreconditionerConfig,
        directory: str,
        *,
        generation: GenerationCost = NOT_APPLICABLE,
        **written: object,
    ) -> ReadCompleted:
        write_result(kind, directory, **written)
        return read_back(directory, generation=generation)

    return write_and_read


def test_completed_results_join_into_one_benchmark(
    read_method: ReadMethod,
    method_workload: Callable[..., CompletedMethodWorkload],
    dataset_presentation: DatasetPresentation,
) -> None:
    jacobi = method_workload(PreconditionerType.JACOBI)

    stored = read_stored_benchmark(
        [
            read_method(PreconditionerType.JACOBI, "jacobi"),
            read_method(PreconditionerType.IDENTITY, "identity"),
        ]
    )

    assert [(method.name, method.config.type) for method in stored.methods] == [
        (PreconditionerName("jacobi"), PreconditionerType.JACOBI),
        (PreconditionerName("identity"), PreconditionerType.IDENTITY),
    ]
    assert [method.source for method in stored.methods] == [
        ResultSource(
            PurePosixPath("results/case/config", name), RESULT_DIGEST, SESSION_ENVIRONMENT.revision
        )
        for name in ("jacobi", "identity")
    ]
    assert (stored.methods[0].systems, stored.methods[0].presentation) == (
        provenance_for(jacobi.planned),
        jacobi.presentation,
    )
    assert (stored.datasets, stored.machine) == (
        {DatasetId("ds"): dataset_presentation},
        SESSION_MACHINE,
    )


def test_a_pod_method_keeps_its_recorded_name_though_its_stored_fit_dataset_is_a_digest(
    tmp_path: Path, read_method: ReadMethod
) -> None:
    fit_dataset = tmp_path / "rhc"
    fit_dataset.mkdir()
    (fit_dataset / "solutions.npy").write_bytes(b"snapshots")
    spec = pod_spec(fit_dataset, 10)

    (method,) = read_stored_benchmark([read_method(spec, "pod")]).methods

    assert method.name == PreconditionerName(spec.name)


def test_a_methods_offline_cost_is_its_stored_fit_beside_the_generation_share_charged(
    read_method: ReadMethod,
) -> None:
    generation = TrainShareOfGeneration(
        Known(8.5, 1024, CostProvenance.HISTORICAL), TrainShare(1.0, FitFolds.TRAIN)
    )
    fit = Unavailable("the fit failed before any timed run")

    (method,) = read_stored_benchmark(
        [read_method(PreconditionerType.JACOBI, "jacobi", generation=generation, fit=fit)]
    ).methods

    assert method.offline == OfflineStages(generation=generation, fit=fit)


def test_a_report_without_a_completed_method_is_rejected() -> None:
    with pytest.raises(NoCompletedMethodError):
        read_stored_benchmark([])


def test_a_method_stored_twice_is_rejected(read_method: ReadMethod) -> None:
    results = [
        read_method(PreconditionerType.JACOBI, "a"),
        read_method(PreconditionerType.JACOBI, "b"),
    ]

    with pytest.raises(ValueError) as raised:
        read_stored_benchmark(results)

    assert str(raised.value) == "method jacobi is stored more than once"


def test_methods_that_planned_different_systems_are_rejected(read_method: ReadMethod) -> None:
    results = [
        read_method(PreconditionerType.JACOBI, "jacobi"),
        read_method(PreconditionerType.IDENTITY, "identity", context=UNSCALED_CONTEXT),
    ]

    with pytest.raises(PlannedSystemsMismatchError) as raised:
        read_stored_benchmark(results)

    assert (raised.value.first, raised.value.other) == ("jacobi", "identity")


@pytest.mark.parametrize(
    "other_machine",
    [replace(SESSION_MACHINE, cpu_model="Other CPU"), replace(SESSION_MACHINE, host="other-host")],
    ids=["cpu-model", "host"],
)
def test_methods_timed_on_different_machines_are_rejected(
    read_method: ReadMethod, other_machine: MachineEnvironment
) -> None:
    results = [
        read_method(PreconditionerType.JACOBI, "jacobi"),
        read_method(
            PreconditionerType.IDENTITY,
            "identity",
            environment=replace(SESSION_ENVIRONMENT, machine=other_machine),
        ),
    ]

    with pytest.raises(MachineMismatchError) as raised:
        read_stored_benchmark(results)

    assert (
        raised.value.first,
        raised.value.other,
        raised.value.first_machine,
        raised.value.other_machine,
    ) == ("jacobi", "identity", SESSION_MACHINE, other_machine)


def test_methods_run_at_different_revisions_of_one_machine_join(read_method: ReadMethod) -> None:
    stored = read_stored_benchmark(
        [
            read_method(PreconditionerType.JACOBI, "jacobi"),
            read_method(
                PreconditionerType.IDENTITY,
                "identity",
                environment=replace(SESSION_ENVIRONMENT, revision=CleanRevision("e" * 40)),
            ),
        ]
    )

    assert [method.source.revision for method in stored.methods] == [
        SESSION_ENVIRONMENT.revision,
        CleanRevision("e" * 40),
    ]


def test_datasets_presented_differently_by_two_methods_are_rejected(
    read_method: ReadMethod, dataset_presentation: DatasetPresentation
) -> None:
    other = replace(
        dataset_presentation, generation=replace(dataset_presentation.generation, root_seed=7)
    )
    results = [
        read_method(PreconditionerType.JACOBI, "jacobi"),
        read_method(PreconditionerType.IDENTITY, "identity", dataset=other),
    ]

    with pytest.raises(ValueError) as raised:
        read_stored_benchmark(results)

    assert str(raised.value) == "methods present dataset ds differently"


def test_a_presentation_of_another_method_is_rejected(
    tmp_path: Path, write_result: Callable[..., CompletedMethodWorkload]
) -> None:
    write_result(PreconditionerType.JACOBI, "jacobi")
    write_result(PreconditionerType.IDENTITY, "identity")
    (tmp_path / "jacobi" / "presentation.toml").write_bytes(
        (tmp_path / "identity" / "presentation.toml").read_bytes()
    )

    with pytest.raises(ValueError) as raised:
        read_result_directory(ResultDirectory(tmp_path / "jacobi"))

    assert str(raised.value) == (
        f"presentation in {tmp_path / 'jacobi'} does not belong to method jacobi"
    )


def test_a_missing_artifact_is_rejected(
    tmp_path: Path, write_result: Callable[..., CompletedMethodWorkload]
) -> None:
    write_result(PreconditionerType.JACOBI, "jacobi")
    (tmp_path / "jacobi" / "convergence.parquet").unlink()

    with pytest.raises(FileNotFoundError):
        read_result_directory(ResultDirectory(tmp_path / "jacobi"))
