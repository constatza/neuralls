"""In-memory stand-in for the ``MlflowClient`` calls model resolution and artifact access make.

Runs, registered model versions and aliases live in dicts. A run's artifact
files are written under ``artifact_root`` because the artifact bytes are what a
resolution test asserts on: with the default ``file://`` artifact URI the real
``MlflowArtifactLeaseManager`` leases them in place with no download, and a run
reported at a remote URI is downloaded by copying from that same directory.
``list_artifacts`` lists that directory, as MLflow's file store does.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from mlflow.entities import FileInfo
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from neuralls.platform.config.tracking_store import ServerStore
from neuralls.platform.tracking.model_registry import CHECKPOINT_ARTIFACT_PATH_TAG

FAKE_STORE = ServerStore(url="http://fake-mlflow.test")
"""The store every fake client answers for; no server is ever contacted."""
FAKE_EXPERIMENT_NAME = "fake-experiment"
FAKE_EXPERIMENT_ID = "1"
_RUN_ID_FORMAT = "run-{:04d}"
_HTTP_ARTIFACT_URI_FORMAT = "http://mlflow.test/artifacts/{run_id}"
_PROXIED_ARTIFACT_URI_FORMAT = "mlflow-artifacts:/" + FAKE_EXPERIMENT_ID + "/{run_id}/artifacts"


class ArtifactLocation(Enum):
    """How a run reports where its artifacts live."""

    FILE_URI = auto()
    """A local ``file://`` URI, leased in place."""
    PLAIN_PATH = auto()
    """A local filesystem path with no scheme, leased in place."""
    HTTP = auto()
    """A remote HTTP artifact server, reached only by a download."""
    PROXIED = auto()
    """The tracking server's ``mlflow-artifacts:`` proxy, reached only by a download."""
    MISSING = auto()
    """No artifact URI at all, as a run created without an artifact store reports it."""


_REMOTE_LOCATIONS = frozenset({ArtifactLocation.HTTP, ArtifactLocation.PROXIED})


def _write_artifact(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


@dataclass(frozen=True, slots=True)
class _FakeRun:
    run_id: str
    run_name: str
    start_time_ms: int
    end_time_ms: int | None
    artifact_dir: Path
    artifact_location: ArtifactLocation
    tags: Mapping[str, str]

    @property
    def artifact_uri(self) -> str | None:
        match self.artifact_location:
            case ArtifactLocation.FILE_URI:
                return self.artifact_dir.as_uri()
            case ArtifactLocation.PLAIN_PATH:
                return str(self.artifact_dir)
            case ArtifactLocation.HTTP:
                return _HTTP_ARTIFACT_URI_FORMAT.format(run_id=self.run_id)
            case ArtifactLocation.PROXIED:
                return _PROXIED_ARTIFACT_URI_FORMAT.format(run_id=self.run_id)
            case ArtifactLocation.MISSING:
                return None

    @property
    def info(self) -> SimpleNamespace:
        return SimpleNamespace(
            run_id=self.run_id,
            run_name=self.run_name,
            start_time=self.start_time_ms,
            end_time=self.end_time_ms,
            artifact_uri=self.artifact_uri,
        )

    @property
    def data(self) -> SimpleNamespace:
        return SimpleNamespace(tags=dict(self.tags))


@dataclass(frozen=True, slots=True)
class _FakeModelVersion:
    name: str
    version: int
    run_id: str
    tags: Mapping[str, str]


@dataclass(slots=True)
class FakeMlflowClient:
    """Seed with ``add_run`` / ``register_model_version``; pass as the client factory.

    ``list_calls`` and ``download_calls`` record every listing and download, in order.
    """

    artifact_root: Path
    tracking_uri: str = FAKE_STORE.uri
    list_calls: list[tuple[str, str]] = field(default_factory=list)
    download_calls: list[tuple[str, str, str]] = field(default_factory=list)
    _runs: list[_FakeRun] = field(default_factory=list)
    _versions: dict[str, list[_FakeModelVersion]] = field(default_factory=dict)
    _aliases: dict[tuple[str, str], int] = field(default_factory=dict)

    def __call__(self, *, tracking_uri: str) -> FakeMlflowClient:
        """Act as the ``MlflowClientFactory``: every call returns this one store."""
        del tracking_uri
        return self

    def add_run(
        self,
        marker: str,
        *,
        run_name: str | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        checkpoints: Mapping[str, str] | None = None,
        artifact_location: ArtifactLocation = ArtifactLocation.FILE_URI,
        tags: Mapping[str, str] | None = None,
    ) -> str:
        """Add a run whose ``model/`` and ``checkpoints/`` hold checkpoints.

        ``checkpoints`` maps relative file name to content and defaults to a
        single ``<marker>.ckpt`` containing ``marker``; pass ``{}`` for a run
        with no artifacts. A run without ``end_time_ms`` is still running, as
        MLflow reports it.
        """
        run_id = _RUN_ID_FORMAT.format(len(self._runs))
        artifact_dir = self.artifact_root / run_id
        files = checkpoints if checkpoints is not None else {f"{marker}.ckpt": marker}
        for directory in ("model", "checkpoints"):
            for name, content in files.items():
                _write_artifact(artifact_dir / directory / name, content)
        self._runs.append(
            _FakeRun(
                run_id=run_id,
                run_name=run_name or marker,
                start_time_ms=len(self._runs) if start_time_ms is None else start_time_ms,
                end_time_ms=end_time_ms,
                artifact_dir=artifact_dir,
                artifact_location=artifact_location,
                tags=dict(tags or {}),
            )
        )
        return run_id

    def add_run_artifact(self, run_id: str, path: str, text: str) -> None:
        """Add one more artifact file to an existing run."""
        _write_artifact(self.artifact_path(run_id, path), text)

    def artifact_path(self, run_id: str, path: str) -> Path:
        """Where the run's artifact ``path`` is stored on disk."""
        return self._run(run_id).artifact_dir / path

    def register_model_version(
        self,
        name: str,
        run_id: str,
        *,
        pinned_path: str | None,
        alias: str | None = None,
    ) -> int:
        """Register the next version of ``name``; ``None`` pin mimics a legacy version."""
        versions = self._versions.setdefault(name, [])
        version = len(versions) + 1
        tags = {} if pinned_path is None else {CHECKPOINT_ARTIFACT_PATH_TAG: pinned_path}
        versions.append(_FakeModelVersion(name, version, run_id, tags))
        if alias is not None:
            self._aliases[(name, alias)] = version
        return version

    def get_registered_model(self, name: str) -> SimpleNamespace:
        if name not in self._versions:
            raise MlflowException(
                f"Registered Model with name={name} not found",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return SimpleNamespace(name=name)

    def search_model_versions(self, filter_string: str) -> list[_FakeModelVersion]:
        name = filter_string.removeprefix("name='").removesuffix("'")
        return list(self._versions.get(name, []))

    def get_model_version(self, name: str, version: str) -> _FakeModelVersion:
        return self._versions[name][int(version) - 1]

    def get_model_version_by_alias(self, name: str, alias: str) -> _FakeModelVersion:
        return self.get_model_version(name, str(self._aliases[(name, alias)]))

    def get_experiment_by_name(self, name: str) -> SimpleNamespace | None:
        if name != FAKE_EXPERIMENT_NAME:
            return None
        return SimpleNamespace(experiment_id=FAKE_EXPERIMENT_ID, name=name)

    def search_experiments(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(experiment_id=FAKE_EXPERIMENT_ID, name=FAKE_EXPERIMENT_NAME)]

    def search_runs(
        self,
        experiment_ids: list[str],
        filter_string: str,
        run_view_type: int,
        max_results: int,
        order_by: list[str],
    ) -> list[_FakeRun]:
        """Newest-first listing; only the unfiltered query the resolver issues is supported."""
        del run_view_type
        if filter_string or order_by != ["attributes.start_time DESC"]:
            raise NotImplementedError(f"FakeMlflowClient cannot evaluate {filter_string!r}")
        if FAKE_EXPERIMENT_ID not in experiment_ids:
            return []
        return sorted(self._runs, key=lambda run: -run.start_time_ms)[:max_results]

    def list_artifacts(self, run_id: str, path: str = "") -> list[FileInfo]:
        """The run's artifacts directly under ``path``, as MLflow lists them; none for a missing path."""
        self.list_calls.append((run_id, path))
        directory = self.artifact_path(run_id, path)
        if not directory.is_dir():
            return []
        return [
            FileInfo(
                path=str(PurePosixPath(path, child.name)),
                is_dir=child.is_dir(),
                file_size=None if child.is_dir() else child.stat().st_size,
            )
            for child in sorted(directory.iterdir())
        ]

    def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
        """Copy a remote run's artifact under ``dst_path``.

        A local run's artifacts are leased in place, so downloading one is a bug in the caller.
        """
        self.download_calls.append((run_id, path, dst_path))
        run = self._run(run_id)
        if run.artifact_location not in _REMOTE_LOCATIONS:
            raise AssertionError(f"unexpected download of {path!r} from {run_id}")
        source = run.artifact_dir / path
        destination = Path(dst_path) / path
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        return str(destination)

    def get_run(self, run_id: str) -> _FakeRun:
        if not any(run.run_id == run_id for run in self._runs):
            raise MlflowException(f"Run '{run_id}' not found", error_code=RESOURCE_DOES_NOT_EXIST)
        return self._run(run_id)

    def _run(self, run_id: str) -> _FakeRun:
        return next(run for run in self._runs if run.run_id == run_id)
