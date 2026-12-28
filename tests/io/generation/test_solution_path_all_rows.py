"""Explicit ``solution_path`` files: ``samples=-1`` gives every binding every row."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from tests.dataset_support import build_test_dataset, generate_config

from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.storage.dataset_readers import load_dense_training_arrays

N_UNKNOWNS = 4
N_SOLUTION_ROWS = 4
SEED = 7


@pytest.fixture
def two_spd_matrices(tmp_path: Path) -> Path:
    """Write two SPD matrices ``A_0.txt``/``A_1.txt`` and return their directory."""
    rng = np.random.default_rng(SEED)
    mat_dir = tmp_path / "matrices"
    mat_dir.mkdir()
    for i in range(2):
        base = rng.standard_normal((N_UNKNOWNS, N_UNKNOWNS))
        matrix = base @ base.T + N_UNKNOWNS * np.eye(N_UNKNOWNS)
        np.savetxt(mat_dir / f"A_{i}.txt", matrix)
    return mat_dir


@pytest.fixture
def solution_rows() -> np.ndarray:
    """Seeded ``(N_SOLUTION_ROWS, N_UNKNOWNS)`` block of distinct solution vectors."""
    rng = np.random.default_rng(SEED)
    return rng.standard_normal((N_SOLUTION_ROWS, N_UNKNOWNS))


@pytest.fixture
def solution_npy(tmp_path: Path, solution_rows: np.ndarray) -> Path:
    """Persist the solution block as a stacked ``.npy`` file."""
    path = tmp_path / "solutions.npy"
    np.save(path, solution_rows)
    return path


@pytest.fixture
def build_archive_dataset(
    two_spd_matrices: Path,
    tmp_path: Path,
) -> Callable[[Path, int], tuple[np.ndarray, np.ndarray]]:
    """Build a ``solution_archive`` dataset from an explicit solution file.

    Returns a callable taking ``(solution_file, samples)`` and returning the stored
    ``(rhs, solutions)`` arrays.
    """

    def _build(solution_file: Path, samples: int) -> tuple[np.ndarray, np.ndarray]:
        dataset_dir = str(tmp_path / f"dataset_{samples}")
        build_test_dataset(
            SourceSpec(
                matrix_path=str(two_spd_matrices / "A_*.txt"),
                solution_path=str(solution_file),
                sample_id_regex=r"(\d+)(?!.*\d)",
            ),
            DatasetSpec(mixture=MixtureSpec(counts={"solution_archive": samples})),
            dataset_dir,
        )
        return load_dense_training_arrays(dataset_dir)

    return _build


def test_explicit_count_above_file_rows_is_capped(
    build_archive_dataset: Callable[[Path, int], tuple[np.ndarray, np.ndarray]],
    solution_npy: Path,
    solution_rows: np.ndarray,
) -> None:
    """``samples=6`` on a 4-row file makes each binding emit the four available rows."""
    _, solutions = build_archive_dataset(solution_npy, 6)

    assert solutions.shape == (2 * N_SOLUTION_ROWS, N_UNKNOWNS)
    np.testing.assert_allclose(solutions[0:4], solution_rows[[0, 1, 2, 3]])
    np.testing.assert_allclose(solutions[4:8], solution_rows[[1, 2, 3, 0]])


@pytest.mark.parametrize(
    ("strategies", "rows"),
    [
        ([{"name": "scaled_solutions", "samples": 3}], 2 * 3),
        ([{"name": "random", "samples": -1}], 2 * N_SOLUTION_ROWS),
        (
            [{"name": "solution_archive", "samples": 3}, {"name": "neutral_ones", "samples": 2}],
            2 * 3 + 2,
        ),
    ],
    ids=["scaled", "open-ended-generated", "beside-a-generated-strategy"],
)
def test_a_config_whose_solution_file_replaces_a_glob_is_generated(
    two_spd_matrices: Path,
    solution_npy: Path,
    tmp_path: Path,
    strategies: list[dict[str, object]],
    rows: int,
) -> None:
    """A strategy fed from ``solution_path`` names no glob, and the file sizes ``-1``.

    Its count is per matrix, of two; a generated strategy's explicit count is a total.
    """
    config = DataConfigFile.model_validate(
        {
            "id": "fed",
            "source": {
                "matrix_path": str(two_spd_matrices / "A_*.txt"),
                "solution_path": str(solution_npy),
                "problem": "Test problem",
            },
            "generation": {"strategy": strategies},
        }
    )

    dataset = generate_config(config, tmp_path)

    assert len(load_dense_training_arrays(dataset)[0]) == rows
