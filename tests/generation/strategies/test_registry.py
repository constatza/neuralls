"""Regression tests for package-level strategy registration."""

from __future__ import annotations

from neuralls.domain.generation.runner import (
    ArchiveStrategyRegistration,
    MatrixStrategyRegistration,
    SingleRhsStrategyRegistration,
    StrategyRegistration,
    _registry,
)
from tests.fakes.archive_source import InMemoryArchiveSource

ARCHIVE_SOURCE = InMemoryArchiveSource()

EXPECTED_STRATEGIES: dict[str, type[StrategyRegistration]] = {
    "constant_forward": MatrixStrategyRegistration,
    "constant_inverse": MatrixStrategyRegistration,
    "eigenvector_forward": MatrixStrategyRegistration,
    "eigenvector_inverse": MatrixStrategyRegistration,
    "gaussian_forward": MatrixStrategyRegistration,
    "gaussian_inverse": MatrixStrategyRegistration,
    "cg_errors": SingleRhsStrategyRegistration,
    "krylov": MatrixStrategyRegistration,
    "neutral_ones": MatrixStrategyRegistration,
    "normal": MatrixStrategyRegistration,
    "random": MatrixStrategyRegistration,
    "residuals": SingleRhsStrategyRegistration,
    "rhs_archive": ArchiveStrategyRegistration,
    "scaled_solutions": ArchiveStrategyRegistration,
    "sinusoidal_field": MatrixStrategyRegistration,
    "jacobi_probes": MatrixStrategyRegistration,
    "solution_archive": ArchiveStrategyRegistration,
    "sparse_rhs": MatrixStrategyRegistration,
    "uniform_forward": MatrixStrategyRegistration,
    "uniform_inverse": MatrixStrategyRegistration,
    "validated_archive": ArchiveStrategyRegistration,
}


def test_all_strategy_modules_register_on_package_import() -> None:
    """Every strategy is registered, with the kind of input it consumes, on package import."""
    assert {
        name: type(registration) for name, registration in _registry._strategies.items()
    } == EXPECTED_STRATEGIES
