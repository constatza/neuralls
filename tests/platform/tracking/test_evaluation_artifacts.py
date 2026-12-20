"""Tests for eval-only MLflow artifact resolution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from tests.fakes.mlflow_client import FakeMlflowClient

from neuralls.platform.tracking.artifact_access import ArtifactLease
from neuralls.platform.tracking.artifact_selection import (
    CHECKPOINT_ARTIFACT_DIR,
    CONFIG_ARTIFACT_DIR,
    SPLIT_ARTIFACT_DIR,
)
from neuralls.platform.tracking.evaluation_artifacts import (
    CorruptCheckpointArtifactError,
    MissingCheckpointArtifactError,
    resolve_training_checkpoint,
    resolve_training_config_artifacts,
    resolve_training_evaluation_artifacts,
    resolve_training_split_artifact,
)

ASSIGNMENT_ID = "assignment-1"
UNASSERTED_SOURCE_URI = "file:///mlartifacts/run/artifacts"  # lease metadata only; no test reads it
CHECKPOINT_FILE = "best.ckpt"
SPLIT_ARTIFACT_PATH = f"{SPLIT_ARTIFACT_DIR}/run_4_split.json"
CONFIG_ARTIFACT_PATH = f"{CONFIG_ARTIFACT_DIR}/job.toml"
WEIGHTS_PAYLOAD = "weights"
SPLIT_PAYLOAD = json.dumps({"train": [0, 1], "validation": [2], "test": [3], "predict": []})
NO_ARTIFACTS: dict[str, str] = {}


@dataclass(slots=True)
class FakeLeaseManager:
    """Leases every artifact in place from one run's artifact directory, recording each call."""

    root: Path
    broken_artifacts: frozenset[str] = frozenset()
    file_calls: list[tuple[str, str]] = field(default_factory=list)
    dir_calls: list[tuple[str, str]] = field(default_factory=list)

    def resolve_file(self, run_id: str, artifact_path: str) -> ArtifactLease:
        self.file_calls.append((run_id, artifact_path))
        return self._resolve(run_id=run_id, artifact_path=artifact_path)

    def resolve_dir(self, run_id: str, artifact_path: str) -> ArtifactLease:
        self.dir_calls.append((run_id, artifact_path))
        return self._resolve(run_id=run_id, artifact_path=artifact_path)

    def _resolve(self, *, run_id: str, artifact_path: str) -> ArtifactLease:
        if artifact_path in self.broken_artifacts:
            raise RuntimeError("lease failed")
        return ArtifactLease(
            path=self.root / artifact_path,
            run_id=run_id,
            artifact_path=artifact_path,
            source_uri=UNASSERTED_SOURCE_URI,
            local_copy=False,
        )


@pytest.fixture
def client(tmp_path: Path) -> FakeMlflowClient:
    return FakeMlflowClient(artifact_root=tmp_path / "artifacts")


@pytest.fixture
def empty_run(client: FakeMlflowClient) -> str:
    """A training run that logged no artifacts."""
    return client.add_run("empty", checkpoints=NO_ARTIFACTS)


@pytest.fixture
def checkpoint_run(client: FakeMlflowClient) -> str:
    """A training run that logged only its checkpoint."""
    return client.add_run("trained", checkpoints={CHECKPOINT_FILE: WEIGHTS_PAYLOAD})


def _leases(client: FakeMlflowClient, run_id: str, *broken: str) -> FakeLeaseManager:
    return FakeLeaseManager(client.artifact_path(run_id, ""), frozenset(broken))


def test_resolve_training_split_file_validates_single_json(
    client: FakeMlflowClient, empty_run: str
) -> None:
    client.add_run_artifact(empty_run, SPLIT_ARTIFACT_PATH, SPLIT_PAYLOAD)
    leases = _leases(client, empty_run)

    result = resolve_training_split_artifact(
        client=client, run_id=empty_run, artifact_leases=leases
    )

    assert result.file == client.artifact_path(empty_run, SPLIT_ARTIFACT_PATH)
    assert result.artifact_path == SPLIT_ARTIFACT_PATH
    assert leases.file_calls == [(empty_run, SPLIT_ARTIFACT_PATH)]


@pytest.mark.parametrize(
    ("listing", "error"),
    [
        ((f"{SPLIT_ARTIFACT_DIR}/notes.txt",), FileNotFoundError),
        ((f"{SPLIT_ARTIFACT_DIR}/first.json", f"{SPLIT_ARTIFACT_DIR}/second.json"), ValueError),
    ],
    ids=["no-json", "multiple-json"],
)
def test_resolve_training_split_file_rejects_anything_but_one_json(
    client: FakeMlflowClient, empty_run: str, listing: tuple[str, ...], error: type[Exception]
) -> None:
    for path in listing:
        client.add_run_artifact(empty_run, path, SPLIT_PAYLOAD)
    leases = _leases(client, empty_run)

    with pytest.raises(error):
        resolve_training_split_artifact(client=client, run_id=empty_run, artifact_leases=leases)

    assert leases.file_calls == []


def test_resolve_training_checkpoint_raises_when_no_checkpoint_artifact(
    client: FakeMlflowClient, empty_run: str
) -> None:
    """A FINISHED run with no checkpoint artifact raises the domain-specific error."""
    leases = _leases(client, empty_run)

    with pytest.raises(MissingCheckpointArtifactError):
        resolve_training_checkpoint(
            client=client,
            run_id=empty_run,
            artifact_leases=leases,
            assignment_id=ASSIGNMENT_ID,
        )

    assert leases.dir_calls == []


def test_resolve_training_checkpoint_returns_checkpoint_when_present(
    client: FakeMlflowClient, checkpoint_run: str
) -> None:
    leases = _leases(client, checkpoint_run)

    result = resolve_training_checkpoint(
        client=client,
        run_id=checkpoint_run,
        artifact_leases=leases,
        assignment_id=ASSIGNMENT_ID,
    )

    assert result == client.artifact_path(
        checkpoint_run, f"{CHECKPOINT_ARTIFACT_DIR}/{CHECKPOINT_FILE}"
    )
    assert leases.dir_calls == [(checkpoint_run, CHECKPOINT_ARTIFACT_DIR)]


def test_resolve_training_checkpoint_raises_corrupt_error_when_lease_fails(
    client: FakeMlflowClient, checkpoint_run: str
) -> None:
    leases = _leases(client, checkpoint_run, CHECKPOINT_ARTIFACT_DIR)

    with pytest.raises(CorruptCheckpointArtifactError) as excinfo:
        resolve_training_checkpoint(
            client=client,
            run_id=checkpoint_run,
            artifact_leases=leases,
            assignment_id=ASSIGNMENT_ID,
        )

    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_resolve_training_config_artifacts_returns_none_when_absent(
    client: FakeMlflowClient, empty_run: str
) -> None:
    leases = _leases(client, empty_run)

    result = resolve_training_config_artifacts(
        client=client, run_id=empty_run, artifact_leases=leases
    )

    assert result.config_dir is None
    assert leases.dir_calls == []


def test_resolve_training_config_artifacts_uses_config_dir_when_present(
    client: FakeMlflowClient, empty_run: str
) -> None:
    client.add_run_artifact(empty_run, CONFIG_ARTIFACT_PATH, "run = {}")
    leases = _leases(client, empty_run)

    result = resolve_training_config_artifacts(
        client=client, run_id=empty_run, artifact_leases=leases
    )

    assert result.config_dir == client.artifact_path(empty_run, CONFIG_ARTIFACT_DIR)
    assert leases.dir_calls == [(empty_run, CONFIG_ARTIFACT_DIR)]


def test_resolve_training_evaluation_artifacts_resolves_all_required_paths(
    client: FakeMlflowClient, checkpoint_run: str
) -> None:
    client.add_run_artifact(checkpoint_run, SPLIT_ARTIFACT_PATH, SPLIT_PAYLOAD)
    client.add_run_artifact(checkpoint_run, CONFIG_ARTIFACT_PATH, "run = {}")

    result = resolve_training_evaluation_artifacts(
        client=client,
        run_id=checkpoint_run,
        artifact_leases=_leases(client, checkpoint_run),
        assignment_id=ASSIGNMENT_ID,
    )

    assert result.checkpoint_path == client.artifact_path(
        checkpoint_run, f"{CHECKPOINT_ARTIFACT_DIR}/{CHECKPOINT_FILE}"
    )
    assert result.split_file == client.artifact_path(checkpoint_run, SPLIT_ARTIFACT_PATH)
    assert result.split_artifact_path == SPLIT_ARTIFACT_PATH
    assert result.config_artifacts.config_dir == client.artifact_path(
        checkpoint_run, CONFIG_ARTIFACT_DIR
    )
