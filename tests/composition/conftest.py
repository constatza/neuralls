"""Fixtures for identity derivation tests: on-disk job and data-profile TOML files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from tests import atomic_support
from tests.dataset_support import build_test_dataset, strip_provenance

type JobWriter = Callable[..., Path]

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
def spd_system() -> tuple[np.ndarray, np.ndarray]:
    """A tiny symmetric positive-definite system: ``(A, rhs block)`` as NumPy arrays."""
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    rhs = np.array([[1.0, 2.0]])
    return matrix, rhs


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
