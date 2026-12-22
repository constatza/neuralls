"""Tests for format-overwrite protection and the provenance stamp in dataset_builder."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuralls.composition.generation.dataset_builder import (
    DatasetProvenanceMismatchError,
    _guard_format_conflict,
    _stamp_dataset_provenance,
)
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.platform.storage.manifest import DatasetArtifact, DatasetScaling
from neuralls.platform.storage.manifest_io import make_dataset_manifest, save_dataset_manifest
from neuralls.shared.system_scaling import GershgorinScaling


def _artifact(fmt: str, path: str = "x", *, rows: int | None = None) -> DatasetArtifact:
    return DatasetArtifact(
        path=path, format=fmt, dtype="float64", shape=(1,), logical_sample_count=rows
    )


@pytest.fixture
def zarr_manifest_dir(tmp_path: Path) -> Path:
    """Dataset directory pre-populated with a zarr manifest."""
    manifest = make_dataset_manifest(
        matrix=_artifact("zarr"),
        rhs=_artifact("zarr"),
        solutions=_artifact("zarr"),
        scaling=DatasetScaling(
            scaling=GershgorinScaling(),
            matrix_norm=1.0,
            matrix_norm_type="spectral",
            matrix_scales={0: 1.0},
        ),
    )
    save_dataset_manifest(tmp_path, manifest)
    return tmp_path


class TestGuardFormatConflict:
    def test_no_manifest_allows_any_format(self, tmp_path: Path) -> None:
        _guard_format_conflict(tmp_path, "zarr")
        _guard_format_conflict(tmp_path, "npy")

    def test_same_format_allows_overwrite(self, zarr_manifest_dir: Path) -> None:
        _guard_format_conflict(zarr_manifest_dir, "zarr")

    def test_different_format_raises(self, zarr_manifest_dir: Path) -> None:
        with pytest.raises(ValueError):
            _guard_format_conflict(zarr_manifest_dir, "npy")


@pytest.fixture
def complete_npy_dataset_dir(tmp_path: Path, dataset_presentation: DatasetPresentation) -> Path:
    """Dataset directory with a manifest whose matrix/rhs/solutions files all exist."""
    rows = dataset_presentation.generation.generated_rows
    for name in ("matrix.npy", "rhs.npy", "solutions.npy"):
        np.save(tmp_path / name, np.zeros(1))
    manifest = make_dataset_manifest(
        matrix=_artifact("npy", "matrix.npy", rows=rows),
        rhs=_artifact("npy", "rhs.npy"),
        solutions=_artifact("npy", "solutions.npy"),
        scaling=DatasetScaling(
            scaling=GershgorinScaling(),
            matrix_norm=1.0,
            matrix_norm_type="spectral",
            matrix_scales={0: 1.0},
        ),
    )
    save_dataset_manifest(tmp_path, manifest)
    return tmp_path


class TestStampRefusesInconsistentProvenance:
    def test_rows_recorded_differently_from_the_persisted_count_raise(
        self,
        complete_npy_dataset_dir: Path,
        dataset_presentation: DatasetPresentation,
    ) -> None:
        """Kills: stamping provenance whose rows are not the persisted sample count."""
        generation = replace(
            dataset_presentation.generation,
            generated_rows=dataset_presentation.generation.generated_rows + 1,
            strategies=(
                replace(
                    dataset_presentation.generation.strategies[0],
                    rows=dataset_presentation.generation.generated_rows + 1,
                ),
            ),
        )
        with pytest.raises(DatasetProvenanceMismatchError) as error:
            _stamp_dataset_provenance(
                complete_npy_dataset_dir,
                generation_usage=None,
                presentation=replace(dataset_presentation, generation=generation),
            )
        assert (error.value.recorded_rows, error.value.persisted_rows) == (
            dataset_presentation.generation.generated_rows + 1,
            dataset_presentation.generation.generated_rows,
        )

    def test_a_manifest_without_a_sample_count_raises(
        self, tmp_path: Path, dataset_presentation: DatasetPresentation
    ) -> None:
        """Kills: silently dropping provenance when the manifest has no sample count."""
        np.save(tmp_path / "x.npy", np.zeros(1))
        manifest = make_dataset_manifest(
            matrix=_artifact("npy", "x.npy"),
            rhs=_artifact("npy", "x.npy"),
            solutions=_artifact("npy", "x.npy"),
            scaling=DatasetScaling(
                scaling=GershgorinScaling(),
                matrix_norm=1.0,
                matrix_norm_type="spectral",
                matrix_scales={0: 1.0},
            ),
        )
        save_dataset_manifest(tmp_path, manifest)
        with pytest.raises(DatasetProvenanceMismatchError) as error:
            _stamp_dataset_provenance(
                tmp_path, generation_usage=None, presentation=dataset_presentation
            )
        assert (error.value.recorded_rows, error.value.persisted_rows) == (
            dataset_presentation.generation.generated_rows,
            None,
        )
