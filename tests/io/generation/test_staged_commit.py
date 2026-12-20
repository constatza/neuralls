"""Committing a staged dataset: atomic commit, identity stamp order, replacement and failures.

A streamed dataset appears at its final path only as one completed commit. Interruption is
injected through the SampleWriter seam in ``dense_streaming`` and each build's stream seam; the
identity stamp is written only after the commit rename. A forced regeneration renames the old
dataset aside, renames the staged dataset into place and only then deletes the old copy, so the
old dataset survives any failed swap and a restore failure never hides the commit error. The
shared source and spec fixtures come from ``tests/atomic_support.py`` through
``tests/io/generation/conftest.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import h5py
import pytest
from scipy.sparse import csr_array
from tests.dataset_support import build_test_dataset

from neuralls.composition.generation import dataset_builder, dense_streaming
from neuralls.domain.generation.sample_writer import SampleWriter
from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.domain.identity import StageIdentity
from neuralls.platform.storage import staged_commit
from neuralls.platform.storage.dataset_digest import dataset_content_digest
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import DatasetFormat, LayoutType, MatrixFormat

_INTERRUPT_AFTER_BATCHES = 1
"""Fail after the first batch, so some rows are written before the stream dies."""

_PARTIAL_SUFFIX = ".partial"
_DATASET_NAME = "dataset"

type PathBuilder = Callable[[Path], Path]


@pytest.fixture
def build_into(
    atomic_source: SourceSpec, atomic_spec: DatasetSpec, dense_format: DatasetFormat
) -> PathBuilder:
    """Run the public streamed build into ``<root>/dataset`` and return that final path."""

    def _build(root: Path) -> Path:
        final = root / _DATASET_NAME
        build_test_dataset(
            atomic_source,
            atomic_spec,
            str(final),
            dataset_format=dense_format,
            force=True,
        )
        return final

    return _build


@pytest.fixture
def reference_digest(build_into: PathBuilder, tmp_path: Path) -> str:
    """Content digest of an uninterrupted run, the target for every rerun."""
    final = build_into(tmp_path / "reference")
    return str(dataset_content_digest(final))


def test_rerun_after_interrupt_regenerates(
    build_into: PathBuilder,
    interrupt_writer: Callable[[int], None],
    monkeypatch: pytest.MonkeyPatch,
    reference_digest: str,
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    interrupt_writer(_INTERRUPT_AFTER_BATCHES)
    with pytest.raises(RuntimeError):
        build_into(root)
    monkeypatch.setattr(dense_streaming, "SampleWriter", SampleWriter)
    final = build_into(root)
    assert str(dataset_content_digest(final)) == reference_digest
    assert not (root / f"{_DATASET_NAME}{_PARTIAL_SUFFIX}").exists()


def test_commit_is_single_rename(
    build_into: PathBuilder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The final path is absent while every array and the manifest are being written.

    The manifest is the last write of the streamed path, so the seam checks the state
    right before it runs: the final name must not exist yet, and the writes must target
    the staging directory.
    """
    root = tmp_path / "run"
    final = root / _DATASET_NAME
    seen: list[tuple[Path, bool]] = []
    original_save: Callable[..., None] = dense_streaming.save_dense_stream_manifest

    def _recording_save(dataset_dir: Path, *args: object, **kwargs: object) -> None:
        seen.append((dataset_dir, final.exists()))
        original_save(dataset_dir, *args, **kwargs)

    monkeypatch.setattr(dense_streaming, "save_dense_stream_manifest", _recording_save)
    build_into(root)
    assert seen == [(root / f"{_DATASET_NAME}{_PARTIAL_SUFFIX}", False)]
    assert final.is_dir()


_RENAME = "rename"
_STAMP = "stamp"


@pytest.fixture
def stage_identity() -> StageIdentity:
    return StageIdentity(stage="generation", key="atomic-commit-test", components={"spec": "fixed"})


@pytest.fixture
def event_log(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record rename and stamp events in the order they happen."""
    events: list[str] = []
    original_rename = staged_commit._rename_staged
    original_stamp: Callable[..., None] = dataset_builder._stamp_dataset_identity

    def _recording_rename(staging: Path, final: Path) -> None:
        events.append(_RENAME)
        original_rename(staging, final)

    def _recording_stamp(dataset_dir: Path, *args: object, **kwargs: object) -> None:
        events.append(_STAMP)
        original_stamp(dataset_dir, *args, **kwargs)

    monkeypatch.setattr(staged_commit, "_rename_staged", _recording_rename)
    monkeypatch.setattr(dataset_builder, "_stamp_dataset_identity", _recording_stamp)
    return events


@pytest.fixture
def interrupt_csr_stream(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    """Make the streamed CSR sink raise on the batch after ``n`` batches were written."""

    def _install(after_batches: int) -> None:
        def _open(
            dataset_format: DatasetFormat,
            container: Path,
            *,
            planned_samples: int,
            layout: LayoutType,
        ) -> object:
            from neuralls.platform.storage import csr_storage

            inner = csr_storage.open_csr_matrix_stream(
                dataset_format, container, planned_samples=planned_samples, layout=layout
            )
            written = 0

            class _InterruptedStream:
                def write_batch(self, samples: Sequence[csr_array]) -> None:
                    nonlocal written
                    if written >= after_batches:
                        raise RuntimeError("injected interruption")
                    written += 1
                    inner.write_batch(samples)

                def close(self) -> object:
                    return inner.close()

            return _InterruptedStream()

        monkeypatch.setattr(
            "neuralls.composition.generation.csr_streaming.open_csr_matrix_stream", _open
        )

    return _install


@pytest.mark.parametrize(
    "matrix_format", [MatrixFormat.DENSE, MatrixFormat.CSR], ids=["dense", "csr"]
)
def test_identity_stamped_after_rename(
    matrix_format: MatrixFormat,
    atomic_source: SourceSpec,
    atomic_spec: DatasetSpec,
    dense_format: DatasetFormat,
    stage_identity: StageIdentity,
    event_log: list[str],
    tmp_path: Path,
) -> None:
    final = tmp_path / "dataset"
    build_test_dataset(
        atomic_source,
        atomic_spec,
        str(final),
        dataset_format=dense_format,
        identity=stage_identity,
        matrix_format=matrix_format,
    )
    assert event_log == [_RENAME, _STAMP]
    manifest = json.loads((final / DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["identity_key"] == stage_identity.key
    assert manifest["content_digest"]


@pytest.mark.parametrize(
    ("matrix_format", "interrupt_fixture"),
    [(MatrixFormat.DENSE, "interrupt_writer"), (MatrixFormat.CSR, "interrupt_csr_stream")],
    ids=["dense", "csr"],
)
def test_interrupted_run_has_no_identity(
    request: pytest.FixtureRequest,
    matrix_format: MatrixFormat,
    interrupt_fixture: str,
    atomic_source: SourceSpec,
    atomic_spec: DatasetSpec,
    dense_format: DatasetFormat,
    stage_identity: StageIdentity,
    event_log: list[str],
    tmp_path: Path,
) -> None:
    """An interrupted dense or CSR build leaves no final directory and stamps nothing."""
    interrupt: Callable[[int], None] = request.getfixturevalue(interrupt_fixture)
    interrupt(_INTERRUPT_AFTER_BATCHES)
    final = tmp_path / "dataset"
    with pytest.raises(RuntimeError):
        build_test_dataset(
            atomic_source,
            atomic_spec,
            str(final),
            dataset_format=dense_format,
            identity=stage_identity,
            matrix_format=matrix_format,
        )
    assert event_log == []
    assert not final.exists()
    for manifest in tmp_path.rglob(DATASET_MANIFEST_FILENAME):
        stored = json.loads(manifest.read_text(encoding="utf-8"))
        assert stored.get("identity_key") is None


_OLD_SUFFIX = ".old"
_REPLACEMENT_SEED = 7
"""Seed of the regenerated dataset; differs from the fixture seed so the content changes."""

type SpecBuilder = Callable[[DatasetSpec], Path]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Per-test output root that holds the dataset directory."""
    run_root = tmp_path / "run"
    run_root.mkdir()
    return run_root


@pytest.fixture
def replace_build(
    atomic_source: SourceSpec, dense_format: DatasetFormat, root: Path
) -> SpecBuilder:
    """Forced streamed build into ``<root>/dataset``; the spec selects the content."""

    def _build(spec: DatasetSpec) -> Path:
        final = root / _DATASET_NAME
        build_test_dataset(atomic_source, spec, str(final), dataset_format=dense_format, force=True)
        return final

    return _build


@pytest.fixture
def replacement_spec(atomic_spec: DatasetSpec) -> DatasetSpec:
    return replace(atomic_spec, mixture=replace(atomic_spec.mixture, seed=_REPLACEMENT_SEED))


def test_forced_regeneration_replaces_old_dataset(
    replace_build: SpecBuilder,
    atomic_spec: DatasetSpec,
    replacement_spec: DatasetSpec,
    root: Path,
) -> None:
    replace_build(atomic_spec)
    old_digest = dataset_content_digest(root / _DATASET_NAME)

    final = replace_build(replacement_spec)

    assert final.is_dir()
    assert dataset_content_digest(final) != old_digest
    assert not (root / f"{_DATASET_NAME}{_OLD_SUFFIX}").exists()
    assert not (root / f"{_DATASET_NAME}{_PARTIAL_SUFFIX}").exists()


def test_failed_replacement_restores_old_dataset(
    replace_build: SpecBuilder,
    atomic_spec: DatasetSpec,
    replacement_spec: DatasetSpec,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replace_build(atomic_spec)
    old_digest = dataset_content_digest(root / _DATASET_NAME)
    final = root / _DATASET_NAME
    staged = staged_commit.staging_dir_for(final)
    original_replace = staged_commit.os.replace

    def _fail_staged_to_final(src: str | Path, dst: str | Path) -> None:
        if Path(src) == staged:
            raise OSError("injected failure at staged-to-final rename")
        original_replace(src, dst)

    monkeypatch.setattr(staged_commit.os, "replace", _fail_staged_to_final)
    with pytest.raises(OSError):
        replace_build(replacement_spec)
    monkeypatch.undo()

    assert final.is_dir()
    assert dataset_content_digest(final) == old_digest
    assert not (root / f"{_DATASET_NAME}{_OLD_SUFFIX}").exists()


def test_stale_old_directory_is_removed_before_replacement(
    replace_build: SpecBuilder,
    atomic_spec: DatasetSpec,
    replacement_spec: DatasetSpec,
    root: Path,
) -> None:
    replace_build(atomic_spec)
    stale = root / f"{_DATASET_NAME}{_OLD_SUFFIX}"
    stale.mkdir()
    (stale / "leftover.txt").write_text("from an earlier crash", encoding="utf-8")

    final = replace_build(replacement_spec)

    assert final.is_dir()
    assert not stale.exists()


def _open_hdf5_file_count() -> int:
    """Number of HDF5 files open in this process; a finished writer must release its file."""
    return h5py.h5f.get_obj_count(types=h5py.h5f.OBJ_FILE)


def test_handles_are_closed_before_staged_rename(
    replace_build: SpecBuilder,
    replacement_spec: DatasetSpec,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The staged rename runs only after the writer has returned and released its file."""
    baseline = _open_hdf5_file_count()
    open_at_rename: list[int] = []
    original_rename = staged_commit._rename_staged

    def _recording_rename(staging: Path, final: Path) -> None:
        open_at_rename.append(_open_hdf5_file_count())
        original_rename(staging, final)

    monkeypatch.setattr(staged_commit, "_rename_staged", _recording_rename)
    final = replace_build(replacement_spec)

    assert open_at_rename == [baseline]
    assert final.is_dir()


def test_leftover_old_is_restored_when_final_is_missing(
    replace_build: SpecBuilder,
    atomic_spec: DatasetSpec,
    replacement_spec: DatasetSpec,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash after the move-aside leaves only ``.old``; the next commit restores it first."""
    replace_build(atomic_spec)
    final = root / _DATASET_NAME
    aside = root / f"{_DATASET_NAME}{_OLD_SUFFIX}"
    old_digest = dataset_content_digest(final)
    final.rename(aside)
    seen_before_write: list[tuple[bool, str]] = []
    original_save: Callable[..., None] = dense_streaming.save_dense_stream_manifest

    def _recording_save(dataset_dir: Path, *args: object, **kwargs: object) -> None:
        seen_before_write.append(
            (aside.exists(), str(dataset_content_digest(final))) if final.exists() else (False, "")
        )
        original_save(dataset_dir, *args, **kwargs)

    monkeypatch.setattr(dense_streaming, "save_dense_stream_manifest", _recording_save)
    replace_build(replacement_spec)

    assert seen_before_write == [(False, str(old_digest))]
    assert dataset_content_digest(final) != old_digest
    assert not aside.exists()


def test_permission_error_on_rename_is_retried(
    replace_build: SpecBuilder,
    replacement_spec: DatasetSpec,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient PermissionError (Windows antivirus or indexing) succeeds on a later try."""
    final = root / _DATASET_NAME
    staged = staged_commit.staging_dir_for(final)
    sleeps: list[float] = []
    failures_left = [2]
    original_replace = staged_commit.os.replace

    def _flaky_replace(src: str | Path, dst: str | Path) -> None:
        if Path(src) == staged and failures_left[0] > 0:
            failures_left[0] -= 1
            raise PermissionError("injected transient lock")
        original_replace(src, dst)

    monkeypatch.setattr(staged_commit.os, "replace", _flaky_replace)
    monkeypatch.setattr(staged_commit.time, "sleep", sleeps.append)
    replace_build(replacement_spec)

    assert failures_left == [0]
    assert sleeps == [staged_commit.RENAME_RETRY_DELAY_SECONDS] * 2
    assert final.is_dir()
    assert not staged.exists()


def test_persistent_permission_error_restores_old_dataset(
    replace_build: SpecBuilder,
    atomic_spec: DatasetSpec,
    replacement_spec: DatasetSpec,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replace_build(atomic_spec)
    final = root / _DATASET_NAME
    old_digest = dataset_content_digest(final)
    staged = staged_commit.staging_dir_for(final)
    attempts: list[Path] = []
    original_replace = staged_commit.os.replace

    def _locked_replace(src: str | Path, dst: str | Path) -> None:
        if Path(src) == staged:
            attempts.append(Path(src))
            raise PermissionError("injected persistent lock")
        original_replace(src, dst)

    monkeypatch.setattr(staged_commit.os, "replace", _locked_replace)
    monkeypatch.setattr(staged_commit.time, "sleep", lambda _: None)
    with pytest.raises(OSError):
        replace_build(replacement_spec)

    assert len(attempts) == staged_commit.RENAME_ATTEMPTS
    assert dataset_content_digest(final) == old_digest


def test_other_os_error_is_not_retried(
    replace_build: SpecBuilder,
    replacement_spec: DatasetSpec,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged = staged_commit.staging_dir_for(root / _DATASET_NAME)
    attempts: list[Path] = []
    sleeps: list[float] = []
    original_replace = staged_commit.os.replace

    def _broken_replace(src: str | Path, dst: str | Path) -> None:
        if Path(src) == staged:
            attempts.append(Path(src))
            raise OSError("injected non-transient failure")
        original_replace(src, dst)

    monkeypatch.setattr(staged_commit.os, "replace", _broken_replace)
    monkeypatch.setattr(staged_commit.time, "sleep", sleeps.append)
    with pytest.raises(OSError):
        replace_build(replacement_spec)

    assert len(attempts) == 1
    assert sleeps == []


class _CommitFailure(OSError):
    """Stands in for the staged rename failing."""


class _RestoreFailure(OSError):
    """Stands in for moving the previous dataset back after a failed rename."""


@pytest.fixture
def existing_dataset(tmp_path: Path) -> Path:
    """A final dataset directory that a forced replacement would move aside."""
    final_dir = tmp_path / "dataset"
    final_dir.mkdir()
    (final_dir / "old.txt").write_text("previous", encoding="utf-8")
    return final_dir


@pytest.fixture
def staged_dir(tmp_path: Path) -> Path:
    """A staging directory holding the new dataset, as ``commit_staged_directory`` leaves it."""
    staging = tmp_path / "dataset.partial"
    staging.mkdir()
    (staging / "new.txt").write_text("replacement", encoding="utf-8")
    return staging


def test_failed_restore_chains_the_original_commit_error(
    existing_dataset: Path,
    staged_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both the commit and the restore fail, the restore error is raised with the cause."""
    real_move = staged_commit._move

    def failing_commit_move(source: Path, destination: Path) -> None:
        if source == staged_dir:
            raise _CommitFailure()
        if source == staged_commit.aside_dir_for(existing_dataset):
            raise _RestoreFailure()
        real_move(source, destination)

    monkeypatch.setattr(staged_commit, "_move", failing_commit_move)
    with pytest.raises(_RestoreFailure) as excinfo:
        staged_commit._rename_staged(staged_dir, existing_dataset)
    assert isinstance(excinfo.value.__cause__, _CommitFailure)


def test_corrupt_manifest_in_target_directory_is_not_overwritten(tmp_path: Path) -> None:
    """A manifest that cannot be parsed must stop the build instead of being replaced."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "manifest.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError):
        build_test_dataset(
            SourceSpec(matrix_path=str(tmp_path / "missing.npy")),
            DatasetSpec(
                mixture=MixtureSpec(counts={"gaussian_forward": 1}, seed=0, shuffle=False),
                scaling=NoScaling(),
            ),
            str(dataset_dir),
            dataset_format="hdf5",
        )
    assert (dataset_dir / "manifest.json").read_text(encoding="utf-8") == "{not json"
