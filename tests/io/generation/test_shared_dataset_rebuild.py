"""Building a dataset every checkout of the machine shares, while others read or build it.

Another checkout's run is a real process: HDF5 refuses a second open within one process for
another reason than the lock.
"""

from __future__ import annotations

import errno
import os
import stat
import subprocess
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tomli_w
from tests.dataset_support import build_test_dataset, dataset_content_digest
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

from neuralls.composition.generation.dataset_builder import start_build
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage import dataset_hold
from neuralls.platform.storage.dataset_hold import (
    BUILD_LOCK_FILENAME,
    DatasetChangedError,
    DatasetInUseError,
    hold_datasets,
    is_lock_refusal,
)
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.manifest import (
    DatasetGenerationIncompleteError,
    DatasetVersion,
    manifest_path_for,
)
from neuralls.platform.storage.manifest_io import read_dataset_manifest, read_dataset_version
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import Digest, content_digest

_REPLACEMENT_SEED = 7
"""Seed of the rebuilt dataset; differs from the fixture seed so the content changes."""

_LATER_NS = 1_000_000
"""Further apart than the time resolution of any file system the tests run on."""

_HOLDER = """
import sys, filelock, h5py
path, mode = sys.argv[1:]
with filelock.FileLock(path) if mode == "lock" else h5py.File(path, mode):
    print("held", flush=True)
    sys.stdin.read()
"""
"""Holds the file until its standard input closes."""

_WINDOWS_REFUSAL = (
    "Unable to synchronously open file (unable to lock file, errno = 0, "
    "error message = 'No error', Win32 GetLastError() = 33)"
)
"""What HDF5 says on Windows about a file another process has open."""


@contextmanager
def _held_elsewhere(path: Path, mode: str) -> Generator[None]:
    """Hold ``path`` in another process, open in h5py's ``mode`` or locked, then kill it."""
    with subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(path), mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout is not None
        try:
            assert holder.stdout.readline() == "held\n"
            yield
        finally:
            holder.kill()


type Build = Callable[[DatasetSpec], Path]


@pytest.fixture
def build(atomic_source: SourceSpec, tmp_path: Path) -> Build:
    """Build a spec into the one shared dataset directory; return that directory."""
    dataset = tmp_path / "shared" / "dataset"

    def _build(spec: DatasetSpec) -> Path:
        build_test_dataset(atomic_source, spec, str(dataset))
        return dataset

    return _build


@pytest.fixture
def dataset(build: Build, atomic_spec: DatasetSpec) -> Path:
    """The finished shared dataset."""
    return build(atomic_spec)


@pytest.fixture
def replacement_spec(atomic_spec: DatasetSpec) -> DatasetSpec:
    """``atomic_spec`` with another data seed."""
    return replace(atomic_spec, mixture=replace(atomic_spec.mixture, seed=_REPLACEMENT_SEED))


def _write_again(path: Path) -> None:
    """Leave ``path`` as writing the same bytes to it later would."""
    later = path.stat().st_mtime_ns + _LATER_NS
    os.utime(path, ns=(later, later))


def _files(dataset: Path) -> dict[str, Digest]:
    names = (HDF5_FILENAME, SPLIT_FILENAME, manifest_path_for(dataset).name)
    return {name: content_digest(dataset / name) for name in names}


def test_a_rebuild_is_refused_while_a_run_reads_the_dataset(
    build: Build, dataset: Path, replacement_spec: DatasetSpec
) -> None:
    before = _files(dataset)

    with (
        _held_elsewhere(dataset / HDF5_FILENAME, "r"),
        pytest.raises(DatasetInUseError) as refused,
    ):
        build(replacement_spec)

    assert (refused.value.dataset_dir, _files(dataset)) == (dataset, before)


def test_a_build_is_refused_until_another_one_ends(
    build: Build, dataset: Path, atomic_spec: DatasetSpec
) -> None:
    """There is no ``dataset.h5`` whose own lock could refuse it, and the other one is killed."""
    reference = dataset_content_digest(dataset)
    (dataset / HDF5_FILENAME).unlink()

    with (
        _held_elsewhere(dataset / BUILD_LOCK_FILENAME, "lock"),
        pytest.raises(DatasetInUseError) as refused,
    ):
        build(atomic_spec)
    build(atomic_spec)

    assert (refused.value.dataset_dir, dataset_content_digest(dataset)) == (dataset, reference)


def test_a_started_build_keeps_others_out_to_its_end(
    build: Build, dataset: Path, replacement_spec: DatasetSpec
) -> None:
    with start_build(dataset, "hdf5"), pytest.raises(DatasetInUseError) as refused:
        build(replacement_spec)

    assert refused.value.dataset_dir == dataset


def test_a_build_that_may_not_replace_the_data_changes_nothing(
    build: Build, dataset: Path, replacement_spec: DatasetSpec
) -> None:
    before = _files(dataset)
    (dataset / HDF5_FILENAME).chmod(stat.S_IREAD)

    with pytest.raises(PermissionError):
        build(replacement_spec)

    assert _files(dataset) == before


@pytest.mark.parametrize(
    ("error", "refusal"),
    [
        (BlockingIOError(errno.EAGAIN, "unable to lock file"), True),
        (OSError(0, _WINDOWS_REFUSAL), True),
        (OSError("Unable to synchronously open file (file signature not found)"), False),
        (PermissionError(errno.EACCES, "unable to open file"), False),
    ],
    ids=["posix", "windows", "damaged", "no-permission"],
)
def test_only_a_lock_held_elsewhere_is_a_refusal(error: OSError, refusal: bool) -> None:
    assert is_lock_refusal(error) is refusal


def test_a_run_is_refused_while_the_dataset_is_written(dataset: Path) -> None:
    with (
        _held_elsewhere(dataset / HDF5_FILENAME, "r+"),
        pytest.raises(DatasetInUseError) as refused,
        hold_datasets((dataset,)),
    ):
        pass

    assert refused.value.dataset_dir == dataset


def test_a_run_is_refused_when_a_build_writes_the_manifest_while_it_starts(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read_as_a_build_ends(dataset_dir: Path) -> DatasetVersion:
        _write_again(manifest_path_for(dataset_dir))
        return read_dataset_version(dataset_dir)

    monkeypatch.setattr(dataset_hold, "read_dataset_version", read_as_a_build_ends)

    with pytest.raises(DatasetInUseError) as refused, hold_datasets((dataset,)):
        pass

    assert refused.value.dataset_dir == dataset


def test_a_started_build_that_ends_early_leaves_a_dataset_no_run_accepts(dataset: Path) -> None:
    with start_build(dataset, "hdf5"):
        pass

    with pytest.raises(DatasetGenerationIncompleteError), hold_datasets((dataset,)):
        pass


@pytest.mark.parametrize(
    "file",
    [HDF5_FILENAME, SPLIT_FILENAME, manifest_path_for(Path()).name],
)
def test_a_dataset_a_killed_build_left_truncated_is_rebuilt(
    build: Build, dataset: Path, atomic_spec: DatasetSpec, file: str
) -> None:
    reference = (dataset_content_digest(dataset), content_digest(dataset / SPLIT_FILENAME))
    path = dataset / file
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])

    build(atomic_spec)

    rebuilt = (dataset_content_digest(dataset), content_digest(dataset / SPLIT_FILENAME))
    assert rebuilt == reference


def test_a_manifest_written_again_with_the_same_bytes_is_a_change(dataset: Path) -> None:
    """What a rebuild of an unchanged config leaves where the file system ignores locks."""
    with hold_datasets((dataset,)) as hold:
        _write_again(manifest_path_for(dataset))

        with pytest.raises(DatasetChangedError):
            hold.require_unchanged(dataset)


_RANDOM: Mapping[str, object] = {"name": "random", "samples": 9}


@dataclass(frozen=True, slots=True)
class Generation:
    """A dataset config that `process_data_from_config` generated once."""

    config: Path
    settings: NeurallsSettings
    timings: InMemoryGenerationTimingStore
    dataset: Path

    def again(self) -> None:
        process_data_from_config(DatasetFile(self.config), self.settings, self.timings)


def _config_document(
    matrix: Path, dataset_format: str = "hdf5", strategy: Mapping[str, object] = _RANDOM
) -> str:
    return tomli_w.dumps(
        {
            "id": "shared",
            "source": {"matrix_path": str(matrix), "problem": "Test problem"},
            "generation": {
                "scaling": {"kind": "none"},
                "strategy": [strategy],
            },
            "output": {"dataset_format": dataset_format},
        }
    )


@pytest.fixture
def generation(tmp_path: Path, neuralls_settings: NeurallsSettings) -> Generation:
    matrix = tmp_path / "matrix.txt"
    np.savetxt(matrix, 2.0 * np.eye(2))
    config = tmp_path / "shared.toml"
    config.write_text(_config_document(matrix), encoding="utf-8")
    timings = InMemoryGenerationTimingStore()
    dataset = process_data_from_config(DatasetFile(config), neuralls_settings, timings)
    return Generation(config, neuralls_settings, timings, dataset)


def test_a_generation_refused_for_a_reader_keeps_the_timing(generation: Generation) -> None:
    before = dict(generation.timings.timings)

    with (
        _held_elsewhere(generation.dataset / HDF5_FILENAME, "r"),
        pytest.raises(DatasetInUseError),
    ):
        generation.again()

    assert generation.timings.timings == before


@pytest.mark.parametrize(
    "refused",
    [
        {"dataset_format": "zarr"},
        {"strategy": {"name": "rhs_archive", "samples": 9}},
        {"strategy": {"name": "random", "samples": 9, "misspelled": 1}},
        {"strategy": {"name": "random", "samples": -1}},
    ],
    ids=["another-format", "archive-without-a-path", "unknown-option", "open-ended-count"],
)
def test_a_generation_refused_for_its_config_keeps_the_dataset_and_its_timing(
    generation: Generation, refused: dict[str, Any]
) -> None:
    before = (dict(generation.timings.timings), _files(generation.dataset))
    matrix = generation.config.parent / "matrix.txt"
    generation.config.write_text(_config_document(matrix, **refused), encoding="utf-8")

    with pytest.raises(ValueError):
        generation.again()

    assert (generation.timings.timings, _files(generation.dataset)) == before


def test_the_manifest_names_the_data_it_describes(
    build: Build, dataset: Path, replacement_spec: DatasetSpec
) -> None:
    first = read_dataset_manifest(dataset).stamp
    build(replacement_spec)
    second = read_dataset_manifest(dataset).stamp

    assert first is not None
    assert second is not None
    assert second.data == content_digest(dataset / HDF5_FILENAME)
    assert first.data != second.data
