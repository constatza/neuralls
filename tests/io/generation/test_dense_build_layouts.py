"""Dense datasets built end to end: stored matrices, row metadata and index-filtered sources."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import zarr
from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.source_streams import (
    EnumerateBy,
)
from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.platform.storage.dataset_readers import (
    load_matrix_sample_index,
    load_parameter_arrays,
    load_row_kind_codes,
)
from neuralls.platform.storage.datasets import (
    load_dataset_manifest,
    load_dense_training_arrays,
    load_matrix_dense_sample,
    resolve_dataset_paths,
)
from neuralls.platform.storage.enum_codecs import decode_row_kind_array
from neuralls.platform.storage.generation_formats import HDF5_FILENAME as DENSE_DATASET_FILE
from neuralls.platform.storage.manifest_io import read_dataset_manifest
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import DatasetFormat, RowKind

type SourceFactory = Callable[[Path], SourceSpec]

_MATRIX = np.array([[3.0, 1.0], [1.0, 2.0]], dtype=np.float64)
_MATRIX_STACK = np.array([[[3.0, 1.0], [1.0, 2.0]], [[6.0, 0.0], [0.0, 4.0]]], dtype=np.float64)
_RHS = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)


def _stack_source(tmp_path: Path) -> SourceSpec:
    """One .npy holding a stack of two matrices."""
    matrix_path = tmp_path / "matrix_stack.npy"
    np.save(matrix_path, _MATRIX_STACK)
    return SourceSpec(matrix_path=str(matrix_path))


def _single_source(tmp_path: Path) -> SourceSpec:
    """One .npy holding a single matrix."""
    matrix_path = tmp_path / "matrix.npy"
    np.save(matrix_path, _MATRIX)
    return SourceSpec(matrix_path=str(matrix_path))


def _single_with_rhs_source(tmp_path: Path) -> SourceSpec:
    """A single matrix with a three-row rhs archive: three rows share one stored matrix."""
    rhs_path = tmp_path / "rhs.npy"
    np.save(rhs_path, _RHS)
    return replace(_single_source(tmp_path), rhs_path=str(rhs_path))


@pytest.mark.parametrize(
    ("make_source", "dataset_format", "count", "expected_rows", "expected_matrices"),
    [
        (_stack_source, "zarr", 2, 2, _MATRIX_STACK),
        (_single_source, "hdf5", 2, 2, _MATRIX[np.newaxis]),
        (_single_with_rhs_source, "zarr", 1, 3, _MATRIX[np.newaxis]),
    ],
    ids=["stack-zarr", "single-hdf5", "single-with-rhs-zarr"],
)
def test_build_dataset_stores_each_source_matrix_once(
    make_source: SourceFactory,
    dataset_format: DatasetFormat,
    count: int,
    expected_rows: int,
    expected_matrices: np.ndarray,
    tmp_path: Path,
) -> None:
    """Every source matrix is stored once, unchanged, whatever the rows built on it."""
    out_dir = tmp_path / "dataset"
    build_test_dataset(
        make_source(tmp_path),
        DatasetSpec(
            mixture=MixtureSpec(counts={"neutral_ones": count}, seed=42, shuffle=False),
            scaling=NoScaling(),
        ),
        str(out_dir),
        dataset_format=dataset_format,
    )

    rhs, solutions = load_dense_training_arrays(out_dir)
    assert rhs.shape == solutions.shape == (expected_rows, 2)
    assert read_dataset_manifest(out_dir).matrix.shape[0] == len(expected_matrices)
    stored = np.stack([load_matrix_dense_sample(out_dir, i) for i in range(len(expected_matrices))])
    np.testing.assert_allclose(stored, expected_matrices)


@pytest.mark.parametrize(
    ("mixture", "expected_row_kinds"),
    [
        (
            MixtureSpec(counts={"neutral_ones": 3}, seed=42, shuffle=False),
            (RowKind.STANDARD, RowKind.STANDARD, RowKind.STANDARD),
        ),
        (
            # One row per probe, the state after stop = 2 steps: CG_INTERNAL, never the base
            # pair.
            MixtureSpec(
                counts={"cg_errors": 2},
                seed=7,
                shuffle=False,
                strategy_overrides={"cg_errors": {"stop": 2, "snapshot_scaling": {"kind": "none"}}},
            ),
            (RowKind.CG_INTERNAL, RowKind.CG_INTERNAL),
        ),
    ],
    ids=["standard", "cg-internal"],
)
def test_build_dataset_persists_row_metadata_artifacts(
    mixture: MixtureSpec, expected_row_kinds: tuple[RowKind, ...], tmp_path: Path
) -> None:
    """Row kinds and matrix indices round-trip through the hdf5 dataset file."""
    out_dir = tmp_path / "dataset_meta"
    build_test_dataset(
        _single_source(tmp_path),
        DatasetSpec(mixture=mixture, scaling=NoScaling()),
        str(out_dir),
        dataset_format="hdf5",
    )

    manifest = load_dataset_manifest(out_dir)
    assert manifest["row_kind"]["path"] == DENSE_DATASET_FILE
    assert manifest["matrix_sample_index"]["path"] == DENSE_DATASET_FILE
    assert decode_row_kind_array(load_row_kind_codes(out_dir)) == expected_row_kinds
    np.testing.assert_array_equal(
        load_matrix_sample_index(out_dir), np.zeros(len(expected_row_kinds), dtype=np.int64)
    )


@pytest.fixture
def subdomain_named_txt_matrices(
    tmp_path: Path, subdomain_matrices: dict[str, np.ndarray]
) -> tuple[Path, int]:
    """The subdomain matrices written to .txt files, for building a real dataset."""
    mat_dir = tmp_path / "subdomain_matrices"
    mat_dir.mkdir()
    for name, matrix in subdomain_matrices.items():
        np.savetxt(mat_dir / name, matrix)
    return mat_dir, 4


def test_build_dataset_exclude_indices_keeps_matrix_and_parameters_streams_consistent(
    tmp_path: Path,
) -> None:
    """exclude_indices must apply uniformly to matrix_path and parameters_paths.

    Regression guard: if a future change threads exclude_indices to only one of the
    glob-based streams opened from the same [source] block, bind_sources' strict
    id-matching would raise "parameters IDs must match matrix IDs" for multi-matrix
    sources instead of silently succeeding.
    """
    mat_dir = tmp_path / "matrices"
    mat_dir.mkdir()
    param_dir = tmp_path / "params"
    param_dir.mkdir()
    rng = np.random.default_rng(11)
    parameter_sets = [
        (10554158, 20662154, 19907116, 20715669),
        (10846921, 25611823, 31377296, 28205425),
        (12000001, 22000002, 32000003, 42000004),
    ]
    n = 4
    for e1, e2, e3, e4 in parameter_sets:
        A = rng.standard_normal((n, n))
        A = A @ A.T + n * np.eye(n)
        stem = f"E1_{e1}_E2_{e2}_E3_{e3}_E4_{e4}"
        np.savetxt(mat_dir / f"{stem}_subdomain_1_Kaa.txt", A)
        np.savetxt(param_dir / f"{stem}_YoungModuli_E1_E2_E3_E4.txt", [e1, e2, e3, e4])

    out_dir = tmp_path / "ds_with_params"
    build_test_dataset(
        SourceSpec(
            matrix_path=str(mat_dir / "*_subdomain_1_Kaa.txt"),
            parameters_paths=(str(param_dir / "*_YoungModuli_E1_E2_E3_E4.txt"),),
            enumerate_by=EnumerateBy.NAME,
            exclude_indices=(1,),
        ),
        DatasetSpec(
            mixture=MixtureSpec(
                counts={"gaussian_forward": 3},
                seed=0,
                shuffle=False,
            ),
            scaling=NoScaling(),
        ),
        str(out_dir),
        dataset_format="zarr",
    )

    matrix_sample_index = load_matrix_sample_index(out_dir)
    assert set(matrix_sample_index.tolist()) == {0, 2}
    (parameters,) = load_parameter_arrays(out_dir)
    # Every row's parameters must match its own binding's matrix id (0 or 2), never the
    # excluded matrix's (1) — proves parameters_paths was filtered in lockstep with matrix_path.
    raw_params_by_matrix_id = {0: parameter_sets[0], 2: parameter_sets[2]}
    for row, matrix_id in enumerate(matrix_sample_index.tolist()):
        np.testing.assert_allclose(parameters[row], raw_params_by_matrix_id[matrix_id])


def test_build_dataset_include_indices_builds_holdout_dataset(
    subdomain_named_txt_matrices: tuple[Path, int],
    tmp_path: Path,
) -> None:
    """A 1-row-per-matrix holdout dataset exposes exactly the included matrix ids."""
    mat_dir, n = subdomain_named_txt_matrices
    sol_dir = tmp_path / "solutions"
    sol_dir.mkdir()
    rng = np.random.default_rng(0)
    for j in range(2):
        np.savetxt(sol_dir / f"sol_{j:03d}.txt", rng.standard_normal(n))
    out_dir = tmp_path / "holdout_dataset"

    build_test_dataset(
        SourceSpec(
            matrix_path=str(mat_dir / "*_subdomain_1_Kaa.txt"),
            enumerate_by=EnumerateBy.NAME,
            include_indices=(0, 2),
        ),
        DatasetSpec(
            mixture=MixtureSpec(
                counts={"solution_archive": 2},
                seed=0,
                shuffle=False,
                strategy_overrides={
                    "solution_archive": {
                        "solutions_glob": str(sol_dir / "sol_*.txt"),
                        "samples": 2,
                    }
                },
            ),
            scaling=NoScaling(),
        ),
        str(out_dir),
        dataset_format="zarr",
    )

    matrix_sample_index = load_matrix_sample_index(out_dir)
    assert set(matrix_sample_index.tolist()) == {0, 2}
    rhs, _solutions = load_dense_training_arrays(out_dir)
    assert rhs.shape[0] == 2
    # Distinct rows load distinct physical matrices.
    mat_arr = zarr.open_array(str(resolve_dataset_paths(out_dir).matrix_path), mode="r")
    assert not np.allclose(mat_arr[0], mat_arr[1])
