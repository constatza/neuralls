"""CSR matrix-directory detection in comparison input validation, for zarr and hdf5 storage."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import h5py
import numpy as np
import pytest
import zarr
from scipy import sparse as scipy_sparse
from scipy.sparse import csr_array, csr_matrix

from neuralls.platform.storage.csr_storage import open_csr_matrix_stream
from neuralls.platform.storage.validation import validate_comparison_matrix_input
from neuralls.shared.types import LayoutType

SEED = 7
CSR_GROUP_KEY = "matrix"
HDF5_FILENAME = "dataset.h5"


@pytest.fixture
def csr_matrices() -> tuple[csr_array, ...]:
    rng = np.random.default_rng(SEED)
    return tuple(
        csr_array(
            cast(csr_matrix, scipy_sparse.random(3, 4, density=0.5, random_state=rng, format="csr"))
        )
        for _ in range(3)
    )


@pytest.fixture
def zarr_csr_group_dir(tmp_path: Path, csr_matrices: tuple[csr_array, ...]) -> Path:
    group_dir = tmp_path / "zarr_csr"
    stream = open_csr_matrix_stream(
        "zarr", group_dir, planned_samples=len(csr_matrices), layout=LayoutType.MANY_MATRICES
    )
    stream.write_batch(csr_matrices)
    stream.close()
    return group_dir


@pytest.fixture
def hdf5_csr_dataset_dir(tmp_path: Path, csr_matrices: tuple[csr_array, ...]) -> Path:
    dataset_dir = tmp_path / "hdf5_csr"
    stream = open_csr_matrix_stream(
        "hdf5",
        dataset_dir / HDF5_FILENAME,
        planned_samples=len(csr_matrices),
        layout=LayoutType.MANY_MATRICES,
    )
    stream.write_batch(csr_matrices)
    stream.close()
    return dataset_dir


@pytest.fixture
def zarr_dir_without_csr_members(tmp_path: Path) -> Path:
    root = tmp_path / "zarr_no_csr"
    zarr.open_group(str(root), mode="w").create_array("unrelated", data=np.zeros(2))
    return root


@pytest.fixture
def hdf5_file_without_matrix_group(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "hdf5_no_csr"
    dataset_dir.mkdir()
    with h5py.File(dataset_dir / HDF5_FILENAME, "w") as file:
        file.create_dataset("unrelated", data=np.zeros(2))
    return dataset_dir


@pytest.mark.parametrize("directory", ["zarr_csr_group_dir", "hdf5_csr_dataset_dir"])
def test_a_csr_matrix_directory_is_accepted(request: pytest.FixtureRequest, directory: str) -> None:
    validate_comparison_matrix_input(request.getfixturevalue(directory))


@pytest.mark.parametrize(
    "directory", ["zarr_dir_without_csr_members", "hdf5_file_without_matrix_group"]
)
def test_a_directory_without_csr_members_is_rejected(
    request: pytest.FixtureRequest, directory: str
) -> None:
    with pytest.raises(ValueError):
        validate_comparison_matrix_input(request.getfixturevalue(directory))
