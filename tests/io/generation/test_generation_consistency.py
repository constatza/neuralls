"""Test that data generation maintains A @ x = b consistency after system scaling.

This test verifies that the orchestration layer does not scale data twice.
Strategies receive the scaled matrix and produce RHS and solutions of the scaled
system. The orchestration layer must not scale that data again.

Regression test for a bug where the dataset builder rescaled the RHS and solutions
that strategies had already produced for the scaled matrix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.platform.storage.datasets import (
    load_dense_training_arrays,
    load_matrix_dense_sample,
)
from neuralls.shared.system_scaling import GershgorinScaling, NoScaling, SystemScaling


@pytest.fixture
def matrix_path(tmp_path: Path) -> str:
    """Create test matrix and return its path."""
    # Create a small SPD matrix for testing
    n = 20
    A = np.random.RandomState(42).randn(n, n)
    A = A.T @ A + np.eye(n) * 10.0

    matrix_file = tmp_path / "test_matrix.txt"
    np.savetxt(matrix_file, A)
    return str(matrix_file)


@pytest.fixture
def solutions_glob(tmp_path: Path, matrix_path: str) -> str:
    """Create solution archive files and return glob pattern."""
    # Load the matrix
    A = np.loadtxt(matrix_path)
    n = A.shape[0]

    # Create solution archive directory
    solutions_dir = tmp_path / "solutions"
    solutions_dir.mkdir()

    # Generate multiple solution files
    rng = np.random.RandomState(42)
    for i in range(100):  # Create enough samples for tests
        solution = rng.randn(n)
        solution_file = solutions_dir / f"solution_{i:03d}.txt"
        np.savetxt(solution_file, solution)

    return str(solutions_dir / "solution_*.txt")


def verify_dataset_consistency(dataset_dir: Path) -> tuple[bool, float]:
    """Verify that (A / alpha) @ x == b / alpha for all samples in dataset.

    The dataset stores the scaled matrix A / alpha directly, and RHS and solutions
    belong to that scaled system, so no additional scaling is needed.

    Args:
        dataset_dir: Path to dataset directory.

    Returns:
        Tuple of (is_consistent, max_relative_error).
    """
    A = load_matrix_dense_sample(dataset_dir, sample_index=0)
    X_rhs, Y_sol = load_dense_training_arrays(dataset_dir)

    max_error = 0.0
    for i in range(len(X_rhs)):
        b_computed = A @ Y_sol[i]
        b_expected = X_rhs[i]
        residual = np.linalg.norm(b_computed - b_expected)
        norm_b = np.linalg.norm(b_expected)
        relative_error = residual / norm_b if norm_b > 0 else residual
        max_error = max(max_error, relative_error)

    return bool(max_error < 1e-10), float(max_error)


@pytest.mark.parametrize(
    ("counts", "shuffle", "archive_options", "scaling"),
    [
        ({"solution_archive": 5}, False, {"shuffle": False}, NoScaling()),
        (
            {"solution_archive": 50, "eigenvector_forward": 30, "eigenvector_inverse": 20},
            True,
            {"shuffle": True, "seed": 42},
            GershgorinScaling(),
        ),
    ],
    ids=["archive-no-scaling", "large-mixed-gershgorin"],
)
def test_dataset_rows_solve_the_stored_scaled_system(
    counts: dict[str, int],
    shuffle: bool,
    archive_options: dict[str, object],
    scaling: SystemScaling,
    tmp_path: Path,
    matrix_path: str,
    solutions_glob: str,
) -> None:
    """Every stored row satisfies A @ x = b for the stored (scaled) matrix, and none is lost."""
    dataset_dir = build_test_dataset(
        SourceSpec(matrix_path=matrix_path),
        DatasetSpec(
            mixture=MixtureSpec(
                counts=counts,
                seed=42,
                shuffle=shuffle,
                strategy_overrides={
                    "solution_archive": {"solutions_glob": solutions_glob, **archive_options}
                },
            ),
            scaling=scaling,
        ),
        str(tmp_path / "dataset"),
    ).directory

    is_consistent, max_error = verify_dataset_consistency(Path(dataset_dir))
    assert is_consistent, f"A @ x != b, max error = {max_error:.2e}"
    rhs, _ = load_dense_training_arrays(Path(dataset_dir))
    assert len(rhs) == sum(counts.values())
