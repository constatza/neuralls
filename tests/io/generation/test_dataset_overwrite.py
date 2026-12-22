"""Regenerating a dataset overwrites its directory in place.

A data-root share refuses to delete or rename a file a past run opened, so generation never
stages a copy and renames it into place: it writes every file of the dataset directory in
place. A rerun after an interrupted build therefore overwrites the partial dataset, and a
regeneration keeps each file's identity while replacing its content. The shared source and spec
fixtures come from ``tests/atomic_support.py`` through ``tests/io/generation/conftest.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from scipy.sparse import csr_array
from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.platform.storage.dataset_digest import dataset_content_digest
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import DatasetFormat, LayoutType, MatrixFormat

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
    ("matrix_format", "interrupt_fixture"),
    [(MatrixFormat.DENSE, "interrupt_writer"), (MatrixFormat.CSR, "interrupt_csr_stream")],
    ids=["dense", "csr"],
)
def test_a_rerun_overwrites_an_interrupted_build(
    request: pytest.FixtureRequest,
    matrix_format: MatrixFormat,
    interrupt_fixture: str,
    build: Build,
    atomic_spec: DatasetSpec,
    dense_format: DatasetFormat,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = dataset_content_digest(build("reference", atomic_spec, dense_format, matrix_format))
    interrupt: Callable[[int], None] = request.getfixturevalue(interrupt_fixture)
    interrupt(_INTERRUPT_AFTER_BATCHES)
    with pytest.raises(RuntimeError):
        build("run", atomic_spec, dense_format, matrix_format)
    monkeypatch.undo()

    rerun = build("run", atomic_spec, dense_format, matrix_format)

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


def test_corrupt_manifest_in_target_directory_is_not_overwritten(tmp_path: Path) -> None:
    """A manifest that cannot be parsed must stop the build instead of being replaced."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "manifest.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError):
        build_test_dataset(
            SourceSpec(matrix_path=str(tmp_path / "missing.npy")),
            DatasetSpec(
                mixture=MixtureSpec(counts={"gaussian_forward": 1}, seed=0),
                scaling=NoScaling(),
            ),
            str(dataset_dir),
            dataset_format="hdf5",
        )
    assert (dataset_dir / "manifest.json").read_text(encoding="utf-8") == "{not json"
