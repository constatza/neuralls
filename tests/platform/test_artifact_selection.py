"""Tests for MLflow artifact selection policy."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from neuralls.platform.tracking.artifact_selection import (
    SPLIT_ARTIFACT_DIR,
    has_artifact_dir,
    list_artifact_files,
)

RUN_ID = "run-1"
SPLIT_FILE_A = f"{SPLIT_ARTIFACT_DIR}/a.json"
EMPTY_ARTIFACTS: tuple[()] = ()


@dataclass(frozen=True)
class FakeArtifact:
    """Minimal MLflow FileInfo-shaped object."""

    path: str
    is_dir: bool = False


class FakeMlflowClient:
    """Minimal MLflow client double for artifact selection tests."""

    def __init__(self, listings: dict[str, tuple[FakeArtifact, ...]]) -> None:
        self._listings = listings
        self.list_calls: list[tuple[str, str]] = []

    def list_artifacts(self, run_id: str, path: str) -> list[FakeArtifact]:
        self.list_calls.append((run_id, path))
        return list(self._listings.get(path, EMPTY_ARTIFACTS))


def test_list_artifact_files_filters_directories() -> None:
    client = FakeMlflowClient(
        {
            SPLIT_ARTIFACT_DIR: (
                FakeArtifact(SPLIT_FILE_A),
                FakeArtifact(f"{SPLIT_ARTIFACT_DIR}/nested", is_dir=True),
            )
        }
    )

    result = list_artifact_files(client, run_id=RUN_ID, artifact_dir=SPLIT_ARTIFACT_DIR)

    assert result == (SPLIT_FILE_A,)
    assert client.list_calls == [(RUN_ID, SPLIT_ARTIFACT_DIR)]


def test_has_artifact_dir_rejects_unsafe_dir_before_listing() -> None:
    client = FakeMlflowClient({})

    with pytest.raises(ValueError):
        has_artifact_dir(client, run_id=RUN_ID, artifact_dir="../config")

    assert client.list_calls == []
