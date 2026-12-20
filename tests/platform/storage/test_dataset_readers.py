from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.platform.storage.dataset_readers import (
    InconsistentMatrixStorageError,
    MissingMatrixSampleIndexError,
    ResolvedDatasetArtifact,
    load_matrix_dense_sample,
    matrix_row,
    resolve_canonical_training_triplet,
    resolve_dataset_artifacts,
    try_read_matrix_scaling,
)
from neuralls.platform.storage.manifest_io import load_dataset_manifest
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import RowKind


def _build_dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    matrix = np.array([[4.0, -1.0], [-1.0, 3.0]], dtype=np.float64)
    matrix_path = root / "matrix.npy"
    np.save(matrix_path, matrix)
    dataset_dir = root / "dataset"
    build_test_dataset(
        SourceSpec(
            matrix_path=str(matrix_path),
        ),
        DatasetSpec(
            mixture=MixtureSpec(
                counts={"neutral_ones": 3},
                seed=42,
                shuffle=False,
            ),
            scaling=NoScaling(),
        ),
        str(dataset_dir),
        dataset_format="hdf5",
    )
    return dataset_dir


def _drop_manifest_matrix_sample_index(dataset_dir: Path) -> None:
    manifest_path = dataset_dir / DATASET_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["matrix_sample_index"] = None
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


_DATASET_DIR = Path("workspace/dataset")


def _matrix_artifact(stored_copies: int) -> ResolvedDatasetArtifact:
    return ResolvedDatasetArtifact(
        path=_DATASET_DIR / "matrix", format="zarr", dtype="float64", shape=(stored_copies,)
    )


@pytest.mark.parametrize(
    ("stored_copies", "bindings", "expected"),
    [
        pytest.param(1, [7, 7, 7, 7, 7], 0, id="one-copy-shared-by-one-id"),
        pytest.param(5, [0, 1, 2, 3, 4], 3, id="one-copy-per-row"),
        pytest.param(5, [4, 4, 9, 9, 2], 3, id="one-copy-per-row-of-shared-ids"),
        pytest.param(3, [5, 5, 9, 2, 5], 2, id="one-copy-per-id-in-first-row-order"),
        pytest.param(3, [5, 5, 9, 5, 2], 0, id="one-copy-per-id-revisited-id"),
    ],
)
def test_matrix_row_maps_a_dataset_row_to_its_stored_copy(
    stored_copies: int, bindings: list[int], expected: int
) -> None:
    row = matrix_row(
        _matrix_artifact(stored_copies),
        np.array(bindings),
        row_index=3,
        dataset_dir=_DATASET_DIR,
    )

    assert row == expected


@pytest.mark.parametrize(
    ("stored_copies", "bindings", "matrix_ids"),
    [
        pytest.param(1, [0, 0, 1, 1, 1], 2, id="one-copy-for-two-ids"),
        pytest.param(3, [0, 1, 2, 3, 4], 5, id="fewer-copies-than-rows"),
        pytest.param(2, [5, 5, 9, 2, 5], 3, id="fewer-copies-than-ids"),
    ],
)
def test_matrix_row_refuses_copies_that_match_no_storage(
    stored_copies: int, bindings: list[int], matrix_ids: int
) -> None:
    with pytest.raises(InconsistentMatrixStorageError) as caught:
        matrix_row(
            _matrix_artifact(stored_copies),
            np.array(bindings),
            row_index=3,
            dataset_dir=_DATASET_DIR,
        )

    error = caught.value
    assert (error.stored_copies, error.rows, error.matrix_ids) == (
        stored_copies,
        len(bindings),
        matrix_ids,
    )


def test_resolve_canonical_training_triplet_selects_first_standard_row(tmp_path: Path) -> None:
    dataset_dir = _build_dataset(tmp_path)

    triplet = resolve_canonical_training_triplet(dataset_dir, sample_index=None)

    assert triplet.sample_index == 0
    assert triplet.matrix_index == 0
    assert triplet.row_kind is RowKind.STANDARD
    assert triplet.matrix.shape == (2, 2)
    assert triplet.rhs.shape == (2,)
    assert triplet.lhs.shape == (2,)


def test_resolve_canonical_training_triplet_rejects_explicit_residual_row(
    tmp_path: Path,
    overwrite_row_kind: Callable[[Path, list[RowKind]], None],
) -> None:
    dataset_dir = _build_dataset(tmp_path)
    overwrite_row_kind(dataset_dir, [RowKind.STANDARD, RowKind.CG_INTERNAL, RowKind.STANDARD])

    with pytest.raises(ValueError):
        resolve_canonical_training_triplet(dataset_dir, sample_index=1)


def test_resolve_canonical_training_triplet_requires_matrix_binding(
    tmp_path: Path,
) -> None:
    """Without the row -> matrix id mapping, no row index is ever read as a matrix id."""
    dataset_dir = _build_dataset(tmp_path)
    _drop_manifest_matrix_sample_index(dataset_dir)

    with pytest.raises(MissingMatrixSampleIndexError) as error:
        resolve_canonical_training_triplet(dataset_dir, sample_index=0)

    assert error.value.dataset_dir == dataset_dir


def test_matrix_scaling_of_a_dataset_without_matrix_binding_is_refused(tmp_path: Path) -> None:
    dataset_dir = _build_dataset(tmp_path)
    _drop_manifest_matrix_sample_index(dataset_dir)

    with pytest.raises(MissingMatrixSampleIndexError) as error:
        try_read_matrix_scaling(dataset_dir, 0)

    assert error.value.dataset_dir == dataset_dir


def test_load_matrix_dense_sample_hands_each_caller_its_own_array(tmp_path: Path) -> None:
    """No process-wide cache: mutating one result cannot change the next read."""
    dataset_dir = _build_dataset(tmp_path)
    first = load_matrix_dense_sample(dataset_dir, sample_index=0)
    expected = first.copy()

    first[:] = 0.0

    np.testing.assert_array_equal(load_matrix_dense_sample(dataset_dir, sample_index=0), expected)


def test_load_dataset_manifest_sees_a_manifest_rewritten_in_process(tmp_path: Path) -> None:
    """A manifest edited after a read is read back as edited, with no cache to clear."""
    dataset_dir = _build_dataset(tmp_path)
    manifest_path = dataset_dir / DATASET_MANIFEST_FILENAME
    raw = load_dataset_manifest(dataset_dir)
    raw["marker"] = "rewritten"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    assert load_dataset_manifest(dataset_dir)["marker"] == "rewritten"


def test_triplet_loads_the_matrix_bound_to_the_row_when_ids_differ_from_rows(
    sparse_id_dataset: Path,
) -> None:
    triplet = resolve_canonical_training_triplet(sparse_id_dataset, sample_index=2)

    assert triplet.matrix_index == 9
    assert triplet.matrix[0, 0] == 9.0


def test_a_directory_without_a_manifest_asks_for_generation(tmp_path: Path) -> None:
    """A dataset that was never generated fails with the remedy, not a bare missing file."""
    missing = tmp_path / "never-generated"

    with pytest.raises(FileNotFoundError) as error:
        resolve_dataset_artifacts(missing)
    assert str(error.value) == (
        f"Dataset manifest not found in '{missing}'. "
        "Re-run the generation pipeline to produce a valid dataset."
    )
