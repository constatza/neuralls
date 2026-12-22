"""Tests for ValidatedArchiveStrategy (refactored with SOLID providers + transforms)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuralls.domain.generation.notices import InvalidPairs
from neuralls.domain.generation.strategies.validated_archive import ValidatedArchiveStrategy
from tests.fakes.archive_source import InMemoryArchiveSource

SOLUTIONS_DIR = Path("archive/solutions")
RHS_DIR = Path("archive/rhs")


@pytest.fixture
def valid_pairs(
    archive_source: InMemoryArchiveSource, sample_matrix: np.ndarray
) -> tuple[Path, Path]:
    """Register valid (solution, RHS) pairs in memory."""
    n = sample_matrix.shape[0]
    rng = np.random.default_rng(11)

    # Generate consistent pairs: b = A @ x
    for i in range(5):
        x = rng.standard_normal(n)
        archive_source.add(SOLUTIONS_DIR / f"sol_{i:03d}.txt", x)
        archive_source.add(RHS_DIR / f"rhs_{i:03d}.txt", sample_matrix @ x)

    return SOLUTIONS_DIR, RHS_DIR


@pytest.fixture
def invalid_pairs(
    archive_source: InMemoryArchiveSource, sample_matrix: np.ndarray
) -> tuple[Path, Path]:
    """Register inconsistent (solution, RHS) pairs in memory."""
    n = sample_matrix.shape[0]
    rng = np.random.default_rng(12)

    # Generate INCONSISTENT pairs: b != A @ x
    for i in range(5):
        archive_source.add(SOLUTIONS_DIR / f"sol_{i:03d}.txt", rng.standard_normal(n))
        archive_source.add(RHS_DIR / f"rhs_{i:03d}.txt", rng.standard_normal(n))

    return SOLUTIONS_DIR, RHS_DIR


def test_validated_archive_generate_valid(
    sample_matrix: np.ndarray, valid_pairs: tuple[Path, Path], archive_source: InMemoryArchiveSource
) -> None:
    """Test generation with valid pairs."""
    solutions_dir, rhs_dir = valid_pairs

    cfg = {
        "samples": 5,
        "solutions_glob": str(solutions_dir / "sol_*.txt"),
        "rhs_glob": str(rhs_dir / "rhs_*.txt"),
        "verification_tolerance": 1e-10,
        "fail_on_invalid": True,
        "seed": 42,
    }

    strategy = ValidatedArchiveStrategy()
    samples = strategy.generate(sample_matrix, cfg=cfg, archive_source=archive_source)
    assert samples.solutions is not None
    assert samples.rhs is not None

    assert samples.matrix is sample_matrix
    assert samples.rhs.shape == (5, 10)
    assert samples.solutions.shape == (5, 10)

    # Verify consistency
    for i in range(5):
        assert samples.solutions is not None
        b_computed = sample_matrix @ samples.solutions[i]
        assert samples.rhs is not None
        residual = np.linalg.norm(b_computed - samples.rhs[i])
        rhs_norm = np.linalg.norm(samples.rhs[i])
        rel_error = residual / rhs_norm
        assert rel_error < 1e-10


def test_validated_archive_generate_invalid_warn(
    sample_matrix: np.ndarray,
    invalid_pairs: tuple[Path, Path],
    archive_source: InMemoryArchiveSource,
) -> None:
    """Invalid pairs are reported and the loaded samples kept when configured to continue."""
    solutions_dir, rhs_dir = invalid_pairs

    cfg = {
        "samples": 5,
        "solutions_glob": str(solutions_dir / "sol_*.txt"),
        "rhs_glob": str(rhs_dir / "rhs_*.txt"),
        "verification_tolerance": 1e-10,
        "fail_on_invalid": False,
        "seed": 42,
    }

    samples = ValidatedArchiveStrategy().generate(
        sample_matrix, cfg=cfg, archive_source=archive_source
    )

    assert samples.solutions.shape[0] == 5
    match samples.notices:
        case (InvalidPairs(total=5, tolerance=1e-10),):
            pass
        case other:
            pytest.fail(f"Expected one InvalidPairs notice over 5 pairs, got {other}")


_VALID_GLOBS = (str(SOLUTIONS_DIR / "sol_*.txt"), str(RHS_DIR / "rhs_*.txt"))


@pytest.mark.parametrize(
    ("archive_fixture", "globs", "samples", "expected_error", "match"),
    [
        ("invalid_pairs", _VALID_GLOBS, 5, ValueError, r"^Found 5/5 invalid pairs "),
        ("valid_pairs", _VALID_GLOBS, 100, ValueError, r"^Requested 100 files but only 5 "),
    ],
    ids=["inconsistent-pairs-with-fail-on-invalid", "more-samples-than-files"],
)
def test_validated_archive_rejects_an_unusable_archive(
    request: pytest.FixtureRequest,
    sample_matrix: np.ndarray,
    archive_source: InMemoryArchiveSource,
    archive_fixture: str,
    globs: tuple[str, str],
    samples: int,
    expected_error: type[Exception],
    match: str,
) -> None:
    """Inconsistent pairs, an empty glob and a request above the file count all raise."""
    request.getfixturevalue(archive_fixture)
    solutions_glob, rhs_glob = globs
    cfg = {
        "samples": samples,
        "solutions_glob": solutions_glob,
        "rhs_glob": rhs_glob,
        "verification_tolerance": 1e-10,
        "fail_on_invalid": True,
        "seed": 42,
    }

    with pytest.raises(expected_error, match=match):
        ValidatedArchiveStrategy().generate(sample_matrix, cfg=cfg, archive_source=archive_source)
