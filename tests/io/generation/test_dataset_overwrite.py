"""Regenerating a dataset overwrites its directory in place.

A data-root share refuses to delete or rename a file a past run opened, so generation never
stages a copy and renames it into place: it writes every file of the dataset directory in
place. A rerun after an interrupted build therefore overwrites the partial dataset, and a
regeneration keeps each file's identity while replacing its content. The shared source and spec
fixtures come from ``tests/atomic_support.py`` through ``tests/io/generation/conftest.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from tests.dataset_support import build_test_dataset, dataset_content_digest

from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.shared.types import DatasetFormat, MatrixFormat

_INTERRUPT_AFTER_BATCHES = 1
"""Fail after the first batch, so some rows are written before the stream dies."""

_REPLACEMENT_SEED = 7
"""Seed of the regenerated dataset; differs from the fixture seed so the content changes."""

type Build = Callable[..., Path]


@pytest.fixture
def build(atomic_source: SourceSpec, tmp_path: Path) -> Build:
    """Run the public streamed build into ``<tmp_path>/<root>/dataset``; return that directory."""

    def _build(
        root: str,
        spec: DatasetSpec,
        dataset_format: DatasetFormat,
        matrix_format: MatrixFormat = MatrixFormat.DENSE,
    ) -> Path:
        dataset_dir = tmp_path / root / "dataset"
        build_test_dataset(
            atomic_source,
            spec,
            str(dataset_dir),
            dataset_format=dataset_format,
            matrix_format=matrix_format,
        )
        return dataset_dir

    return _build


def test_a_rerun_overwrites_an_interrupted_build(
    interrupt_writer: Callable[[int], None],
    build: Build,
    atomic_spec: DatasetSpec,
    dense_format: DatasetFormat,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = dataset_content_digest(build("reference", atomic_spec, dense_format))
    interrupt_writer(_INTERRUPT_AFTER_BATCHES)
    with pytest.raises(RuntimeError):
        build("run", atomic_spec, dense_format)
    monkeypatch.undo()

    rerun = build("run", atomic_spec, dense_format)

    assert dataset_content_digest(rerun) == reference


def test_regeneration_overwrites_each_file_in_place(build: Build, atomic_spec: DatasetSpec) -> None:
    first = build("run", atomic_spec, "hdf5")
    old_digest = dataset_content_digest(first)
    old_inode = (first / HDF5_FILENAME).stat().st_ino

    second = build(
        "run",
        replace(atomic_spec, mixture=replace(atomic_spec.mixture, seed=_REPLACEMENT_SEED)),
        "hdf5",
    )

    assert second == first
    assert dataset_content_digest(second) != old_digest
    assert (second / HDF5_FILENAME).stat().st_ino == old_inode
