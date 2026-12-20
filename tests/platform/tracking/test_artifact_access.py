"""Tests for lease-backed MLflow artifact access."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fakes.mlflow_client import ArtifactLocation, FakeMlflowClient

from neuralls.platform.tracking.artifact_access import (
    MlflowArtifactLeaseManager,
    normalize_artifact_path,
)

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_FILE = "best.ckpt"
CHECKPOINT_ARTIFACT_PATH = f"{CHECKPOINT_DIR}/{CHECKPOINT_FILE}"
SPLIT_DIR = "splits"
SPLIT_FILE = "split.json"
SPLIT_ARTIFACT_PATH = f"{SPLIT_DIR}/{SPLIT_FILE}"
WEIGHTS_PAYLOAD = "weights"
EMPTY_JSON = "{}"
NO_ARTIFACTS: dict[str, str] = {}


@pytest.fixture
def client(tmp_path: Path) -> FakeMlflowClient:
    return FakeMlflowClient(artifact_root=tmp_path / "mlartifacts")


def _run_with(client: FakeMlflowClient, location: ArtifactLocation, path: str, text: str) -> str:
    """A run at ``location`` holding one artifact file."""
    run_id = client.add_run("run", checkpoints=NO_ARTIFACTS, artifact_location=location)
    client.add_run_artifact(run_id, path, text)
    return run_id


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (CHECKPOINT_ARTIFACT_PATH, CHECKPOINT_ARTIFACT_PATH),
    ],
)
def test_normalize_artifact_path_accepts_relative_paths(raw: str, expected: str) -> None:
    assert normalize_artifact_path(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "/",
        f"/{CHECKPOINT_ARTIFACT_PATH}",
        rf"\{CHECKPOINT_DIR}\{CHECKPOINT_FILE}",
        rf"{CHECKPOINT_DIR}\{CHECKPOINT_FILE}",
        ".",
        f"{CHECKPOINT_DIR}/../{CHECKPOINT_FILE}",
        f"../{CHECKPOINT_FILE}",
        f"{CHECKPOINT_DIR}/./{CHECKPOINT_FILE}",
    ],
)
def test_normalize_artifact_path_rejects_unsafe_paths(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_artifact_path(raw)


def test_local_file_uri_artifact_is_borrowed_without_download(client: FakeMlflowClient) -> None:
    run_id = _run_with(client, ArtifactLocation.FILE_URI, CHECKPOINT_ARTIFACT_PATH, WEIGHTS_PAYLOAD)
    checkpoint = client.artifact_path(run_id, CHECKPOINT_ARTIFACT_PATH)

    with MlflowArtifactLeaseManager(client=client) as leases:
        lease = leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)

    assert lease.path == checkpoint.resolve()
    assert lease.local_copy is False
    assert client.download_calls == []
    assert checkpoint.exists()


def test_local_plain_path_directory_is_borrowed_without_download(
    client: FakeMlflowClient,
) -> None:
    run_id = _run_with(client, ArtifactLocation.PLAIN_PATH, SPLIT_ARTIFACT_PATH, EMPTY_JSON)

    with MlflowArtifactLeaseManager(client=client) as leases:
        lease = leases.resolve_dir(run_id, SPLIT_DIR)

    assert lease.path == client.artifact_path(run_id, SPLIT_DIR).resolve()
    assert lease.local_copy is False
    assert client.download_calls == []


def test_remote_file_artifact_is_materialized_and_cleaned(client: FakeMlflowClient) -> None:
    run_id = _run_with(client, ArtifactLocation.HTTP, CHECKPOINT_ARTIFACT_PATH, WEIGHTS_PAYLOAD)

    with MlflowArtifactLeaseManager(client=client) as leases:
        lease = leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)
        materialized_path = lease.path
        materialized_root = materialized_path.parents[1]
        assert materialized_path.read_text(encoding="utf-8") == WEIGHTS_PAYLOAD
        assert materialized_root.name.startswith("neuralls-mlflow-artifacts-")
        assert lease.local_copy is True

    assert len(client.download_calls) == 1
    assert client.download_calls[0][:2] == (run_id, CHECKPOINT_ARTIFACT_PATH)
    assert client.download_calls[0][2]
    assert not materialized_root.exists()


def test_remote_directory_artifact_is_materialized_and_cleaned(client: FakeMlflowClient) -> None:
    run_id = _run_with(client, ArtifactLocation.PROXIED, SPLIT_ARTIFACT_PATH, EMPTY_JSON)

    with MlflowArtifactLeaseManager(client=client) as leases:
        lease = leases.resolve_dir(run_id, SPLIT_DIR)
        materialized_path = lease.path
        assert (materialized_path / SPLIT_FILE).exists()
        assert lease.local_copy is True

    assert not materialized_path.exists()


def test_resolve_requires_active_context(client: FakeMlflowClient) -> None:
    run_id = client.add_run("run", checkpoints=NO_ARTIFACTS)
    leases = MlflowArtifactLeaseManager(client=client)

    with pytest.raises(RuntimeError):
        leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)


def test_repeated_resolution_reuses_one_lease(client: FakeMlflowClient) -> None:
    run_id = _run_with(client, ArtifactLocation.HTTP, CHECKPOINT_ARTIFACT_PATH, WEIGHTS_PAYLOAD)

    with MlflowArtifactLeaseManager(client=client) as leases:
        first = leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)
        second = leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)

    assert first == second
    assert len(client.download_calls) == 1


def test_missing_local_artifact_fails_without_download(client: FakeMlflowClient) -> None:
    # The split file only makes the run directory exist; the checkpoint asked for is absent.
    run_id = _run_with(client, ArtifactLocation.PLAIN_PATH, SPLIT_ARTIFACT_PATH, EMPTY_JSON)

    with (
        MlflowArtifactLeaseManager(client=client) as leases,
        pytest.raises(FileNotFoundError),
    ):
        leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)

    assert client.download_calls == []


def test_missing_artifact_uri_fails(client: FakeMlflowClient) -> None:
    run_id = client.add_run(
        "run", checkpoints=NO_ARTIFACTS, artifact_location=ArtifactLocation.MISSING
    )

    with (
        MlflowArtifactLeaseManager(client=client) as leases,
        pytest.raises(RuntimeError),
    ):
        leases.resolve_file(run_id, CHECKPOINT_ARTIFACT_PATH)
