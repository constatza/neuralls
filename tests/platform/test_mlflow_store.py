"""`MlflowIdentityStore`: exact-key, experiment-scoped, deterministic run lookup."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
import tomli_w
from loguru import logger
from mlflow.tracking import MlflowClient
from tests.measurement_support import NO_REFERENCE, NO_RESIDUAL, SINGLE_RUN
from tests.presentation_support import PreparedMethodFactory
from tests.provenance_support import provenance_for
from tests.recipe_support import GAUSSIAN

from neuralls.composition.comparison.models import (
    CompletedMethodWorkload,
    canonical_method_config,
)
from neuralls.composition.tracking.run_specs import build_benchmark_method_run_spec
from neuralls.domain.identity import Reused, StageIdentity
from neuralls.domain.presentation.methods import ExecutedMethod
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models import (
    MatrixSetupEvent,
    MeasuredPeakMemory,
    SetupCompleted,
    SolveAttempt,
    SolveConverged,
    SystemTag,
)
from neuralls.domain.solver.models.cost import NO_OFFLINE_COST
from neuralls.domain.solver.reporting.aggregation import summarize_method_workload
from neuralls.domain.solver.reporting.event_frames import validate_decoded_solve_frame
from neuralls.platform.config.models.preconditioner import NeuralPreconditionerConfig
from neuralls.platform.reporting.benchmark_events import (
    METHOD_ARTIFACT_DIR,
    MethodBenchmarkArtifacts,
    write_method_benchmark_artifacts,
)
from neuralls.platform.tracking.mlflow_store import (
    MlflowIdentityStore,
    _validate_method_artifacts,
    find_reusable_benchmark_method,
)
from neuralls.shared.digest import Digest, Json, canonical_digest
from neuralls.shared.rhs_recipe import recipe_key
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import (
    ComputeDevice,
    DatasetId,
    MatrixId,
    MethodDataEvidence,
    NoFitDataEvidence,
    PreconditionerName,
    SetupEventId,
    SystemId,
    VerifiedCheckpointDataEvidence,
)

EXPERIMENT = "Train-Case"
CONFIG_DIGEST = "sha256:" + "a" * 64

type RunFactory = Callable[..., str]


@pytest.fixture
def client(mlflow_tracking_uri: str) -> MlflowClient:
    """Client bound to the isolated store."""
    return MlflowClient(tracking_uri=mlflow_tracking_uri)


@pytest.fixture
def identity() -> StageIdentity:
    """Identity under test."""
    return StageIdentity.build(
        "training", {"dataset": canonical_digest("d"), "job": canonical_digest("j")}
    )


@pytest.fixture
def other_identity() -> StageIdentity:
    """Identity differing in one component."""
    return StageIdentity.build(
        "training", {"dataset": canonical_digest("d"), "job": canonical_digest("J2")}
    )


@pytest.fixture
def make_run(client: MlflowClient) -> RunFactory:
    """Create a run with explicit start time, status and tags in a named experiment."""

    def _make(
        identity: StageIdentity,
        *,
        start: int,
        status: str = "FINISHED",
        experiment: str = EXPERIMENT,
    ) -> str:
        found = client.get_experiment_by_name(experiment)
        experiment_id = found.experiment_id if found else client.create_experiment(experiment)
        run = client.create_run(experiment_id, start_time=start, tags=identity.tags())
        client.set_terminated(run.info.run_id, status=status, end_time=start + 1)
        return run.info.run_id

    return _make


@pytest.fixture
def store(mlflow_tracking_uri: str) -> MlflowIdentityStore:
    """Store for the training experiment, no checkpoint requirement."""
    return MlflowIdentityStore(tracking_uri=mlflow_tracking_uri, experiment=EXPERIMENT)


def test_missing_experiment_is_a_miss(store: MlflowIdentityStore, identity: StageIdentity) -> None:
    """No experiment means nothing to reuse."""
    assert store.find(identity) is None


def test_newest_finished_run_with_the_exact_key_wins(
    store: MlflowIdentityStore, identity: StageIdentity, make_run: RunFactory
) -> None:
    """Among equal-key runs the newest wins."""
    make_run(identity, start=1000)
    newest = make_run(identity, start=2000)
    assert store.find(identity) == Reused(run_id=newest)


def test_other_key_failed_and_other_experiment_runs_never_match(
    store: MlflowIdentityStore,
    identity: StageIdentity,
    other_identity: StageIdentity,
    make_run: RunFactory,
) -> None:
    """Different key, non-FINISHED status and other experiments are all ignored."""
    good = make_run(identity, start=1000)
    make_run(other_identity, start=5000)
    make_run(identity, start=6000, status="FAILED")
    make_run(identity, start=7000, experiment="Other")
    assert store.find(identity) == Reused(run_id=good)


def test_run_without_checkpoint_falls_back_to_older_run(
    mlflow_tracking_uri: str, identity: StageIdentity, make_run: RunFactory
) -> None:
    """A newer FINISHED run lacking a checkpoint does not shadow an older complete one."""
    older = make_run(identity, start=1000)
    make_run(identity, start=2000)
    store = MlflowIdentityStore(
        tracking_uri=mlflow_tracking_uri, experiment=EXPERIMENT, require_checkpoint=True
    )
    with patch(
        "neuralls.platform.tracking.mlflow_store.has_checkpoint_artifact",
        side_effect=lambda run_id, **_: run_id == older,
    ):
        assert store.find(identity) == Reused(run_id=older)


def test_walk_is_not_capped_by_page_size(
    store: MlflowIdentityStore,
    mlflow_tracking_uri: str,
    identity: StageIdentity,
    make_run: RunFactory,
) -> None:
    """More broken newer runs than one page cannot hide an older good run."""
    good = make_run(identity, start=1)
    for offset in range(3):
        make_run(identity, start=100 + offset)
    strict = MlflowIdentityStore(
        tracking_uri=mlflow_tracking_uri, experiment=EXPERIMENT, require_checkpoint=True
    )
    with (
        patch("neuralls.platform.tracking.mlflow_store._PAGE_SIZE", 2),
        patch(
            "neuralls.platform.tracking.mlflow_store.has_checkpoint_artifact",
            side_effect=lambda run_id, **_: run_id == good,
        ),
    ):
        assert strict.find(identity) == Reused(run_id=good)


@pytest.fixture
def reuse_workload(prepared_method: PreparedMethodFactory) -> CompletedMethodWorkload:
    """A one-system converged jacobi workload on dataset ``ds``."""
    method = PreconditionerName("jacobi")
    planned = (SystemTag(DatasetId("ds"), GAUSSIAN, MatrixId(0), 0, SystemId("s0")),)
    setup = MatrixSetupEvent(
        SetupEventId("setup-0"),
        DatasetId("ds"),
        MatrixId(0),
        method,
        1.0,
        (1.0,),
        MeasuredPeakMemory(1),
        SetupCompleted(memo_warm_s=0.5, memo_warm_samples_s=(0.5,)),
        setup_device=ComputeDevice.CPU,
    )
    attempt = SolveAttempt(
        SetupEventId("setup-0"),
        SystemId("s0"),
        DatasetId("ds"),
        GAUSSIAN,
        MatrixId(0),
        0,
        method,
        2.0,
        (2.0,),
        MeasuredPeakMemory(1),
        SolveConverged(2, 1e-8),
        NO_RESIDUAL,
        NO_REFERENCE,
        SINGLE_RUN,
        solve_device=ComputeDevice.CPU,
    )
    return CompletedMethodWorkload(
        method=method,
        planned=planned,
        setup_events=(setup,),
        solve_attempts=(attempt,),
        diagnostics=(),
        offline_cost=NO_OFFLINE_COST,
        workload_peak_memory=MeasuredPeakMemory(2),
        config_digest=CONFIG_DIGEST,
        method_config={"name": "jacobi"},
        data_evidence=NoFitDataEvidence(),
        presentation=ExecutedMethod(prepared_method(str(method)), ()),
    )


@pytest.fixture
def write_artifacts(
    group_datasets: dict[DatasetId, DatasetPresentation],
) -> Callable[[CompletedMethodWorkload, Path], None]:
    """Write the complete artifact set of a workload into a directory."""

    def write(workload: CompletedMethodWorkload, root: Path) -> None:
        summary = summarize_method_workload(
            workload.method,
            workload.planned,
            workload.setup_events,
            workload.solve_attempts,
            workload.workload_peak_memory,
        )
        write_method_benchmark_artifacts(
            workload,
            summary,
            root,
            systems=provenance_for(workload.planned),
            datasets=group_datasets,
        )

    return write


@pytest.fixture
def method_artifacts(
    tmp_path: Path,
    reuse_workload: CompletedMethodWorkload,
    write_artifacts: Callable[[CompletedMethodWorkload, Path], None],
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Create one complete method artifact set for content-validation tests."""
    write_artifacts(reuse_workload, tmp_path)
    paths = {name: str(tmp_path / name) for name in MethodBenchmarkArtifacts.file_names()}
    return paths, ("s0",)


@pytest.fixture
def info_messages() -> Iterator[list[str]]:
    """Collect loguru INFO-and-above messages emitted during a test."""
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    yield messages
    logger.remove(sink_id)


def _log_method_run(
    client: MlflowClient,
    source: Path,
    *,
    tags: dict[str, str],
    names: tuple[str, ...],
) -> str:
    """Create a FINISHED method child holding the named artifacts from ``source``."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    run = client.create_run(experiment_id, tags=tags)
    for name in names:
        client.log_artifact(run.info.run_id, str(source / name), artifact_path=METHOD_ARTIFACT_DIR)
    client.set_terminated(run.info.run_id, status="FINISHED")
    return run.info.run_id


def _find_reusable(
    client: MlflowClient,
    *,
    config_digest: str,
    system_ids: tuple[str, ...],
    method_config: Mapping[str, Json],
) -> Reused | None:
    return find_reusable_benchmark_method(
        tracking_uri=client.tracking_uri,
        experiment=EXPERIMENT,
        method="jacobi",
        config_digest=config_digest,
        system_ids=system_ids,
        method_config=method_config,
        data_evidence=NoFitDataEvidence(),
    )


def test_reuse_accepts_valid_required_artifact_contents(
    method_artifacts: tuple[dict[str, str], tuple[str, ...]],
) -> None:
    paths, system_ids = method_artifacts

    _validate_method_artifacts(
        paths,
        method="jacobi",
        config_digest=CONFIG_DIGEST,
        system_ids=system_ids,
        method_config={"name": "jacobi"},
        data_evidence=NoFitDataEvidence(),
    )


type ArtifactPaths = dict[str, str]


def _unchanged(paths: ArtifactPaths) -> None:
    """Leave every stored artifact as written."""


def _overwrite(name: str, text: str) -> Callable[[ArtifactPaths], None]:
    def mutate(paths: ArtifactPaths) -> None:
        Path(paths[name]).write_text(text, encoding="utf-8")

    return mutate


def _edit_toml(
    name: str, edit: Callable[[dict[str, Any]], object]
) -> Callable[[ArtifactPaths], None]:
    def mutate(paths: ArtifactPaths) -> None:
        payload = tomllib.loads(Path(paths[name]).read_text(encoding="utf-8"))
        edit(payload)
        Path(paths[name]).write_text(tomli_w.dumps(payload), encoding="utf-8")

    return mutate


def _drop_attempt(summary: dict[str, Any]) -> None:
    summary["counts"]["missing_system_ids"] = ["s0"]
    summary["counts"]["attempted_rhs"] = 0


@dataclass(frozen=True, slots=True)
class _ReuseRequest:
    """What a reuse lookup asks the stored method artifacts to match."""

    method: str
    config_digest: Digest
    system_ids: tuple[str, ...]
    method_config: Mapping[str, Json]
    data_evidence: MethodDataEvidence


def _as_requested(request: _ReuseRequest) -> _ReuseRequest:
    return request


@pytest.mark.parametrize(
    ("mutate", "request_change", "error", "message"),
    [
        (
            _edit_toml("presentation.toml", lambda payload: payload.pop("data_origin")),
            _as_requested,
            KeyError,
            "'data_origin'",
        ),
        (
            _unchanged,
            lambda request: replace(
                request, data_evidence=VerifiedCheckpointDataEvidence("sha256:" + "b" * 64)
            ),
            ValueError,
            "stored method data origin does not match current resolution",
        ),
        (
            _overwrite("presentation.toml", "{"),
            _as_requested,
            tomllib.TOMLDecodeError,
            "",
        ),
        (
            _unchanged,
            lambda request: replace(request, method="amg"),
            ValueError,
            "stored presentation does not belong to requested method",
        ),
        (
            _overwrite("method_config.toml", 'name = "other"\n'),
            _as_requested,
            ValueError,
            "method config artifact does not match requested workload",
        ),
        (
            _edit_toml("summary.toml", _drop_attempt),
            _as_requested,
            ValueError,
            "summary attempted count does not match solve events",
        ),
        (
            _edit_toml(
                "summary.toml",
                lambda payload: payload["memory"].update(status="measured", peak_bytes=-1),
            ),
            _as_requested,
            ValueError,
            "summary peak memory bytes must be a non-negative integer",
        ),
        (
            _edit_toml("summary.toml", lambda payload: payload["memory"].pop("status")),
            _as_requested,
            ValueError,
            "unknown summary memory status",
        ),
        (
            _edit_toml("summary.toml", lambda payload: payload.pop("offline")),
            _as_requested,
            TypeError,
            "the summary has no offline cost block",
        ),
        (
            _edit_toml(
                "summary.toml", lambda payload: payload["offline"]["fit"].update(status="free")
            ),
            _as_requested,
            ValueError,
            "'free' is not a valid StageStatus",
        ),
    ],
    ids=[
        "presentation-without-data-origin",
        "changed-data-origin",
        "corrupt-presentation",
        "presentation-of-another-method",
        "other-method-config",
        "incomplete-attempts",
        "negative-peak-memory",
        "memory-without-status",
        "summary-without-offline-cost",
        "unknown-offline-fit-status",
    ],
)
def test_reuse_rejects_a_stored_artifact_set_that_does_not_match_the_request(
    method_artifacts: tuple[ArtifactPaths, tuple[str, ...]],
    mutate: Callable[[ArtifactPaths], None],
    request_change: Callable[[_ReuseRequest], _ReuseRequest],
    error: type[Exception],
    message: str,
) -> None:
    """An empty message row only pins the error type (tomllib owns that message's text)."""
    paths, system_ids = method_artifacts
    mutate(paths)
    request = request_change(
        _ReuseRequest(
            method="jacobi",
            config_digest=CONFIG_DIGEST,
            system_ids=system_ids,
            method_config={"name": "jacobi"},
            data_evidence=NoFitDataEvidence(),
        )
    )

    with pytest.raises(error, match=re.escape(message)):
        _validate_method_artifacts(
            paths,
            method=request.method,
            config_digest=request.config_digest,
            system_ids=request.system_ids,
            method_config=request.method_config,
            data_evidence=request.data_evidence,
        )


def test_reuse_misses_a_run_with_planned_systems_differing_from_requested_ids(
    tmp_path: Path,
    client: MlflowClient,
    reuse_workload: CompletedMethodWorkload,
    write_artifacts: Callable[[CompletedMethodWorkload, Path], None],
    info_messages: list[str],
) -> None:
    """Tags claim ``s1`` while the stored planned systems are ``s0``."""
    write_artifacts(reuse_workload, tmp_path)
    _, tags = build_benchmark_method_run_spec(
        prepared=reuse_workload.presentation.prepared,
        notation=NotationPolicy.default(),
        config_digest=CONFIG_DIGEST,
        system_ids=("s1",),
    )
    run_id = _log_method_run(
        client,
        tmp_path,
        tags=tags.as_mlflow_tags(),
        names=MethodBenchmarkArtifacts.file_names(),
    )

    assert (
        _find_reusable(
            client,
            config_digest=CONFIG_DIGEST,
            system_ids=("s1",),
            method_config=reuse_workload.method_config,
        )
        is None
    )
    assert info_messages == [
        (
            f"Run {run_id} is not reusable for method {reuse_workload.method}: "
            "planned systems do not match requested workload"
        )
    ]


@pytest.mark.parametrize("missing", ("planned_systems.parquet", "presentation.toml"))
def test_reuse_misses_a_run_lacking_a_required_artifact(
    tmp_path: Path,
    client: MlflowClient,
    reuse_workload: CompletedMethodWorkload,
    write_artifacts: Callable[[CompletedMethodWorkload, Path], None],
    info_messages: list[str],
    missing: str,
) -> None:
    write_artifacts(reuse_workload, tmp_path)
    _, tags = build_benchmark_method_run_spec(
        prepared=reuse_workload.presentation.prepared,
        notation=NotationPolicy.default(),
        config_digest=CONFIG_DIGEST,
        system_ids=("s0",),
    )
    present = tuple(name for name in MethodBenchmarkArtifacts.file_names() if name != missing)
    run_id = _log_method_run(client, tmp_path, tags=tags.as_mlflow_tags(), names=present)

    assert (
        _find_reusable(
            client,
            config_digest=CONFIG_DIGEST,
            system_ids=("s0",),
            method_config=reuse_workload.method_config,
        )
        is None
    )
    assert info_messages == [
        (
            f"Run {run_id} is not reusable for method {reuse_workload.method}: "
            f"missing artifacts {[missing]}."
        )
    ]


def test_reuse_ignores_checkpoint_lease_path_but_rejects_changed_content(
    tmp_path: Path,
    client: MlflowClient,
    reuse_workload: CompletedMethodWorkload,
    write_artifacts: Callable[[CompletedMethodWorkload, Path], None],
) -> None:
    """Equivalent checkpoint leases reuse one child; changed bytes miss."""
    first_path = tmp_path / "lease-a" / "model.pt"
    second_path = tmp_path / "lease-b" / "model.pt"
    changed_path = tmp_path / "lease-c" / "model.pt"
    for path in (first_path, second_path, changed_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    first_path.write_bytes(b"weights-v1")
    second_path.write_bytes(b"weights-v1")
    changed_path.write_bytes(b"weights-v2")
    first_config = NeuralPreconditionerConfig(checkpoint_path=first_path)
    second_config = NeuralPreconditionerConfig(checkpoint_path=second_path)
    changed_config = NeuralPreconditionerConfig(checkpoint_path=changed_path)
    assert canonical_method_config(first_config) == canonical_method_config(second_config)
    assert canonical_method_config(first_config) != canonical_method_config(changed_config)
    config_digest = canonical_digest(first_config)

    workload = replace(
        reuse_workload,
        config_digest=config_digest,
        method_config=canonical_method_config(first_config),
    )
    method_artifacts = tmp_path / "fixture-artifacts"
    write_artifacts(workload, method_artifacts)
    _, tags = build_benchmark_method_run_spec(
        prepared=workload.presentation.prepared,
        notation=NotationPolicy.default(),
        config_digest=config_digest,
        system_ids=("s0",),
    )
    _log_method_run(
        client,
        method_artifacts,
        tags=tags.as_mlflow_tags(),
        names=MethodBenchmarkArtifacts.file_names(),
    )

    first_hit = _find_reusable(
        client,
        config_digest=config_digest,
        system_ids=("s0",),
        method_config=canonical_method_config(first_config),
    )
    second_hit = _find_reusable(
        client,
        config_digest=canonical_digest(second_config),
        system_ids=("s0",),
        method_config=canonical_method_config(second_config),
    )
    changed_miss = _find_reusable(
        client,
        config_digest=canonical_digest(changed_config),
        system_ids=("s0",),
        method_config=canonical_method_config(changed_config),
    )
    assert first_hit == second_hit
    assert first_hit is not None
    assert changed_miss is None


def test_failed_solve_frame_rejects_convergence_only_residual() -> None:
    frame = pl.DataFrame(
        {
            "setup_event_id": ["setup"],
            "system_id": ["system"],
            "dataset": ["ds"],
            "recipe": [recipe_key(GAUSSIAN)],
            "matrix_id": [0],
            "rhs_ordinal": [0],
            "method": ["jacobi"],
            "solve_s": [1.0],
            "samples_s": [[1.0]],
            "peak_memory_bytes": [None],
            "memory_status": ["unknown"],
            "solve_status": ["failed"],
            "iterations": [1],
            "final_relative_residual": [float("nan")],
            "failure_reason": ["limit"],
        }
    )

    with pytest.raises(ValueError):
        validate_decoded_solve_frame(frame)
