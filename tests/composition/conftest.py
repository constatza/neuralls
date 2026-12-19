"""Composition fixtures: on-disk job and data-profile files, small matrices and hdf5 datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
import torch
from scipy.sparse import csr_array, diags, identity, kron

from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.shared.system_scaling import NoScaling, SystemScaling
from tests import atomic_support
from tests.dataset_support import build_test_dataset, strip_provenance
from tests.solver_support import tridiagonal_spd

type JobWriter = Callable[..., Path]


class Hdf5DatasetBuilder(Protocol):
    """Build an unshuffled hdf5 dataset over one matrix file or matrices keyed by matrix id."""

    def __call__(
        self,
        matrices: np.ndarray | Mapping[int, np.ndarray],
        counts: Mapping[str, int],
        *,
        name: str = ...,
        seed: int = ...,
        scaling: SystemScaling = ...,
    ) -> Path: ...


# Re-exported so these tests share the seeded dense-generation fixtures with the other conftest.
atomic_matrix_dir = atomic_support.atomic_matrix_dir
atomic_source = atomic_support.atomic_source
atomic_spec = atomic_support.atomic_spec

_JOB = """\
# a comment that must never matter
[run]
type = "train"
seed = 42
precision = "64"
data = "{profile}"

{experiment}
[model]
name = "ScaleEquivariantEmbeddedFactorizedFFNN"
num_layers = {num_layers}

[training.trainer]
max_epochs = 1
"""

_PROFILE = """\
[data]
name = "FlexibleDataset"
batch_size = {batch_size}
pin_memory = true
shuffle = true

[data.module]
name = "ArrayDataModule"
"""


@pytest.fixture
def write_job(tmp_path: Path) -> JobWriter:
    """Write a train-job TOML plus the data-profile TOML it references."""

    def _write(
        *,
        root: Path | None = None,
        num_layers: int = 2,
        batch_size: int = 256,
        experiment_name: str | None = None,
        comment: str = "",
    ) -> Path:
        base = root or tmp_path / "case"
        (base / "jobs").mkdir(parents=True, exist_ok=True)
        (base / "profiles").mkdir(parents=True, exist_ok=True)
        (base / "profiles" / "data.toml").write_text(
            _PROFILE.format(batch_size=batch_size), encoding="utf-8"
        )
        experiment = f'[experiment]\nname = "{experiment_name}"\n' if experiment_name else ""
        job = base / "jobs" / "job.toml"
        job.write_text(
            comment
            + _JOB.format(
                profile="../profiles/data.toml", experiment=experiment, num_layers=num_layers
            ),
            encoding="utf-8",
        )
        return job

    return _write


@pytest.fixture
def tracing_matrix() -> np.ndarray:
    """A 24x24 symmetric positive-definite matrix with a spread spectrum, seeded."""
    factor = np.random.default_rng(7).standard_normal((24, 24))
    return factor @ factor.T + 24.0 * np.eye(24)


@pytest.fixture
def tracing_rhs(tracing_matrix: np.ndarray) -> np.ndarray:
    """Seven independent right-hand sides for ``tracing_matrix``, seeded."""
    return np.random.default_rng(11).standard_normal((7, tracing_matrix.shape[0]))


@pytest.fixture
def stale_dataset_dir(tmp_path: Path, atomic_source: SourceSpec, atomic_spec: DatasetSpec) -> Path:
    """A generated dataset whose manifest predates provenance."""
    target = tmp_path / "stale"
    build_test_dataset(atomic_source, atomic_spec, str(target))
    strip_provenance(target)
    return target


LAPLACIAN_GRID_SIDE = 8
"""Side of the 2D Laplacian; the system has LAPLACIAN_GRID_SIDE**2 = 64 unknowns."""
TRIDIAGONAL_SIZE = 6
NO_SCALING = NoScaling()


@pytest.fixture
def laplacian_csr() -> csr_array:
    """Symmetric positive-definite 2D 5-point Laplacian as CSR."""
    one_d = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(LAPLACIAN_GRID_SIDE, LAPLACIAN_GRID_SIDE))
    eye = identity(LAPLACIAN_GRID_SIDE, format="csr")
    return csr_array(kron(eye, one_d) + kron(one_d, eye))


@pytest.fixture
def tridiagonal() -> torch.Tensor:
    """A small dense SPD tridiagonal matrix every preconditioner kind can set up on."""
    return tridiagonal_spd(TRIDIAGONAL_SIZE)


@pytest.fixture
def build_hdf5_dataset(tmp_path: Path) -> Hdf5DatasetBuilder:
    """Build a dataset named ``name`` over one matrix file or over ``A_<id>.npy`` files."""

    def build(
        matrices: np.ndarray | Mapping[int, np.ndarray],
        counts: Mapping[str, int],
        *,
        name: str = "dataset",
        seed: int = 42,
        scaling: SystemScaling = NO_SCALING,
    ) -> Path:
        matrix_dir = tmp_path / f"{name}-matrices"
        matrix_dir.mkdir(parents=True)
        match matrices:
            case np.ndarray():
                matrix_path = matrix_dir / "matrix.npy"
                np.save(matrix_path, matrices)
            case Mapping():
                for matrix_id, matrix in matrices.items():
                    np.save(matrix_dir / f"A_{matrix_id}.npy", matrix)
                matrix_path = matrix_dir / "A_*.npy"
        dataset_dir = tmp_path / name
        build_test_dataset(
            SourceSpec(matrix_path=str(matrix_path)),
            DatasetSpec(
                mixture=MixtureSpec(counts=dict(counts), seed=seed, shuffle=False),
                scaling=scaling,
            ),
            str(dataset_dir),
            dataset_format="hdf5",
        )
        return dataset_dir

    return build
