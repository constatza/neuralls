"""Rebuilding a dataset every checkout of the machine shares, while others read or rebuild it.

The reader runs in its own process, as another checkout's run does: HDF5 refuses a second open
within one process for another reason than the lock.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from tests.dataset_support import build_test_dataset, dataset_content_digest
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

from neuralls.composition.generation import dataset_builder
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dataset_hold import DatasetChangedError, DatasetInUseError
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.manifest import GenerationInProgress, manifest_path_for
from neuralls.platform.storage.manifest_io import (
    mark_generation_in_progress,
    read_dataset_manifest,
    read_manifest_state,
)
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import content_digest

_REPLACEMENT_SEED = 7
"""Seed of the rebuilt dataset; differs from the fixture seed so the content changes."""

_READER = """
import sys, h5py
with h5py.File(sys.argv[1], "r"):
    print("open", flush=True)
    sys.stdin.read()
"""
"""Holds the file open until its standard input closes."""


@contextmanager
def _read_elsewhere(path: Path) -> Generator[None]:
    """Hold ``path`` open for reading in another process."""
    with subprocess.Popen(
        [sys.executable, "-c", _READER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as reader:
        assert reader.stdout is not None
        assert reader.stdout.readline() == "open\n"
        yield
        reader.communicate()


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
def replacement_spec(atomic_spec: DatasetSpec) -> DatasetSpec:
    """``atomic_spec`` with another data seed."""
    return replace(atomic_spec, mixture=replace(atomic_spec.mixture, seed=_REPLACEMENT_SEED))


def test_a_rebuild_is_refused_while_a_reader_holds_the_dataset_and_changes_no_file(
    build: Build, atomic_spec: DatasetSpec, replacement_spec: DatasetSpec
) -> None:
    dataset = build(atomic_spec)
    (dataset / SPLIT_FILENAME).write_text("{}", encoding="utf-8")
    before = content_digest(dataset)

    with _read_elsewhere(dataset / HDF5_FILENAME), pytest.raises(DatasetInUseError) as refused:
        build(replacement_spec)

    assert (refused.value.dataset_dir, content_digest(dataset)) == (dataset, before)


def test_a_refused_rebuild_keeps_the_timing_of_the_dataset_it_left(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    np.savetxt(tmp_path / "matrix.txt", 2.0 * np.eye(2))
    document = {
        "id": "shared",
        "source": {"matrix_path": str(tmp_path / "matrix.txt"), "problem": "Test problem"},
        "generation": {"scaling": {"kind": "none"}, "strategy": [{"name": "random", "samples": 9}]},
    }
    config = tmp_path / "shared.toml"
    config.write_text(tomli_w.dumps(document), encoding="utf-8")
    timings = InMemoryGenerationTimingStore()
    dataset = process_data_from_config(DatasetFile(config), neuralls_settings, timings)
    before = dict(timings.timings)

    with _read_elsewhere(dataset / HDF5_FILENAME), pytest.raises(DatasetInUseError):
        process_data_from_config(DatasetFile(config), neuralls_settings, timings)

    assert timings.timings == before


def _truncate(path: Path) -> None:
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


@pytest.mark.parametrize(
    "damaged",
    [
        lambda dataset: dataset / HDF5_FILENAME,
        manifest_path_for,
    ],
    ids=["data", "manifest"],
)
def test_a_dataset_a_killed_build_left_truncated_is_rebuilt(
    build: Build, atomic_spec: DatasetSpec, damaged: Callable[[Path], Path]
) -> None:
    dataset = build(atomic_spec)
    reference = dataset_content_digest(dataset)
    _truncate(damaged(dataset))

    assert dataset_content_digest(build(atomic_spec)) == reference


def test_a_build_whose_mark_another_build_replaced_fails_and_leaves_the_others_mark(
    build: Build, atomic_spec: DatasetSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer_for = dataset_builder._streamed_writer_for
    marks: list[GenerationInProgress] = []

    def overtaken_writer_for(*layout: object) -> dataset_builder.StreamedWriter:
        write = writer_for(*layout)

        def write_then_lose_the_dataset(source, spec, dataset_dir, dataset_format):
            written = write(source, spec, dataset_dir, dataset_format)
            marks.append(mark_generation_in_progress(dataset_dir, dataset_format))
            return written

        return write_then_lose_the_dataset

    monkeypatch.setattr(dataset_builder, "_streamed_writer_for", overtaken_writer_for)

    with pytest.raises(DatasetChangedError) as overtaken:
        build(atomic_spec)

    assert [read_manifest_state(overtaken.value.dataset_dir)] == marks


def test_the_manifest_names_the_data_it_describes(
    build: Build, atomic_spec: DatasetSpec, replacement_spec: DatasetSpec
) -> None:
    dataset = build(atomic_spec)
    first = read_dataset_manifest(dataset).stamp
    build(replacement_spec)
    second = read_dataset_manifest(dataset).stamp

    assert first is not None
    assert second is not None
    assert second.data == content_digest(dataset / HDF5_FILENAME)
    assert first.data != second.data
