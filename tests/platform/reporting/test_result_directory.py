"""A compare method's result directory: written by the file sinks, read back whole."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import tomli_w
from tests.environment_support import MEASURED_AT
from tests.provenance_support import (
    SOLVER_CONTEXT,
    datasets_for,
    provenance_for,
    workload_summary,
)

from neuralls.composition.comparison.models import CompletedMethodWorkload
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.reporting.event_frames import build_setup_frame, build_solve_frame
from neuralls.platform.config.models.preconditioner import PreconditionerType
from neuralls.platform.reporting.benchmark_events import method_config_digest
from neuralls.platform.reporting.method_outcome import MethodFailed
from neuralls.platform.reporting.result_directory import (
    ConfigDigestMismatchError,
    FileBenchmarkMethodSink,
    FileWorkflowFailureSink,
    read_result_datasets,
)
from neuralls.platform.reporting.result_envelope import (
    ENVIRONMENT_FILE,
    MEASURED_AT_FIELD,
    OUTCOME_FILE,
    NonUtcMomentError,
)
from neuralls.platform.reporting.stored_benchmark import (
    CompletedResult,
    IncompleteResultError,
    ResultDirectory,
    read_result_directory,
)
from neuralls.platform.storage.manifest import DatasetVersion
from neuralls.shared.digest import parse_digest
from neuralls.shared.runtime_environment import (
    CleanRevision,
    EnvironmentFieldsError,
    MachineEnvironment,
    RuntimeEnvironment,
    Unreported,
)
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName
from neuralls.shared.workflow_failures import (
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
)

ENVIRONMENT = RuntimeEnvironment(
    MachineEnvironment(
        host="test-host",
        device_name="cpu",
        cpu_model="Test CPU",
        cpu_logical_count=16,
        torch_threads=4,
        torch_version="2.9.1",
        torchalg_version="0.5.0",
        python_version="3.13.1",
        torchalg_revision=Unreported.UNKNOWN,
    ),
    revision=CleanRevision("5132b697"),
)
OTHER_DIGEST = "sha256:" + "b" * 64
MADE_FROM = (
    DatasetVersion(DatasetId("ds"), parse_digest("sha256:" + "d" * 64), parse_digest(OTHER_DIGEST)),
    DatasetVersion(
        DatasetId("fit"), parse_digest(OTHER_DIGEST), parse_digest("sha256:" + "e" * 64)
    ),
)


@pytest.fixture
def jacobi(method_workload: Callable[..., CompletedMethodWorkload]) -> CompletedMethodWorkload:
    """A workload whose config digest is the digest of its method configuration."""
    workload = method_workload(PreconditionerType.JACOBI)
    return replace(workload, config_digest=method_config_digest(workload.method_config))


@pytest.fixture
def sink(
    tmp_path: Path, jacobi: CompletedMethodWorkload, dataset_presentation: DatasetPresentation
) -> FileBenchmarkMethodSink:
    return FileBenchmarkMethodSink(
        directory=tmp_path / "jacobi",
        datasets=datasets_for(jacobi.planned, dataset_presentation),
        solver_contexts={tag.system_id: SOLVER_CONTEXT for tag in jacobi.planned},
        environment=ENVIRONMENT,
        measured_at=MEASURED_AT,
        made_from=MADE_FROM,
    )


def test_a_completed_method_reads_back_from_its_result_directory(
    sink: FileBenchmarkMethodSink, jacobi: CompletedMethodWorkload
) -> None:
    sink.record_method(jacobi, workload_summary(jacobi))

    match read_result_directory(ResultDirectory(sink.directory)):
        case CompletedResult(
            method=method, datasets=datasets, environment=environment, measured_at=measured_at
        ):
            pass
        case failed:
            pytest.fail(f"expected a completed result, read {failed}")
    assert {path.name for path in sink.directory.iterdir()} == {
        "setup_events.parquet",
        "solve_attempts.parquet",
        "convergence.parquet",
        "planned_systems.parquet",
        "summary.toml",
        "method_config.toml",
        "presentation.toml",
        "environment.toml",
        "datasets.toml",
        "outcome.toml",
    }
    assert (environment, measured_at, datasets) == (ENVIRONMENT, MEASURED_AT, sink.datasets)
    assert read_result_datasets(sink.directory) == MADE_FROM
    assert (
        method.name,
        method.config_digest,
        method.presentation,
        method.fit,
        method.systems,
    ) == (
        jacobi.method,
        jacobi.config_digest,
        jacobi.presentation,
        jacobi.offline_fit,
        provenance_for(jacobi.planned),
    )
    assert method.setup_events.equals(build_setup_frame(jacobi.setup_events))
    assert method.solve_attempts.equals(build_solve_frame(jacobi.solve_attempts))


def test_a_failed_method_reads_back_from_its_result_directory(tmp_path: Path) -> None:
    context = ComparisonMatrixFailureContext(
        phase=ComparisonMatrixPhase.REALIZED_FACT_CAPTURE,
        method=PreconditionerName("jacobi"),
        dataset=DatasetId("ds"),
        matrix_id=MatrixId(3),
    )
    FileWorkflowFailureSink(tmp_path, MADE_FROM).record(context, RuntimeError("setup diverged"))

    assert read_result_directory(ResultDirectory(tmp_path)) == MethodFailed(
        context, "RuntimeError", "setup diverged"
    )
    assert read_result_datasets(tmp_path) == MADE_FROM


def test_a_summary_digest_that_is_not_the_stored_configs_is_rejected(
    sink: FileBenchmarkMethodSink, jacobi: CompletedMethodWorkload
) -> None:
    sink.record_method(jacobi, workload_summary(jacobi))
    summary_path = sink.directory / "summary.toml"
    summary = tomllib.loads(summary_path.read_text(encoding="utf-8"))
    summary["method"]["config_digest"] = OTHER_DIGEST
    summary_path.write_text(tomli_w.dumps(summary), encoding="utf-8")

    with pytest.raises(ConfigDigestMismatchError) as raised:
        read_result_directory(ResultDirectory(sink.directory))

    assert (raised.value.recorded, raised.value.recomputed) == (OTHER_DIGEST, jacobi.config_digest)


def test_a_result_directory_without_its_outcome_is_incomplete(
    sink: FileBenchmarkMethodSink, jacobi: CompletedMethodWorkload
) -> None:
    sink.record_method(jacobi, workload_summary(jacobi))
    (sink.directory / OUTCOME_FILE).unlink()

    with pytest.raises(IncompleteResultError) as raised:
        read_result_directory(ResultDirectory(sink.directory))

    assert raised.value.directory == sink.directory


@pytest.mark.parametrize(
    ("measured_at", "error"),
    [
        (None, EnvironmentFieldsError),
        ("2026-12-22T16:05:09+02:00", NonUtcMomentError),
    ],
    ids=["missing", "not-utc"],
)
def test_an_environment_without_a_utc_measurement_time_is_rejected(
    sink: FileBenchmarkMethodSink,
    jacobi: CompletedMethodWorkload,
    measured_at: str | None,
    error: type[ValueError],
) -> None:
    sink.record_method(jacobi, workload_summary(jacobi))
    environment_path = sink.directory / ENVIRONMENT_FILE
    fields = tomllib.loads(environment_path.read_text(encoding="utf-8"))
    del fields[MEASURED_AT_FIELD]
    if measured_at is not None:
        fields[MEASURED_AT_FIELD] = measured_at
    environment_path.write_text(tomli_w.dumps(fields), encoding="utf-8")

    with pytest.raises(error):
        read_result_directory(ResultDirectory(sink.directory))
