"""Regression tests for generation strategy row-kind classification."""

from __future__ import annotations

from neuralls.domain.generation.semantics import classify_strategy_row_kind
from neuralls.shared.types import GenerationStrategyKind, RowKind

_EXPECTED_ROW_KINDS = [
    (GenerationStrategyKind.RANDOM, RowKind.STANDARD),
    (GenerationStrategyKind.NORMAL, RowKind.STANDARD),
    (GenerationStrategyKind.KRYLOV, RowKind.STANDARD),
    (GenerationStrategyKind.RHS_ARCHIVE, RowKind.STANDARD),
    (GenerationStrategyKind.SOLUTION_ARCHIVE, RowKind.STANDARD),
    (GenerationStrategyKind.VALIDATED_ARCHIVE, RowKind.STANDARD),
    (GenerationStrategyKind.SCALED_SOLUTIONS, RowKind.STANDARD),
    (GenerationStrategyKind.SPARSE_RHS, RowKind.STANDARD),
    (GenerationStrategyKind.RESIDUALS, RowKind.CG_INTERNAL),
    (GenerationStrategyKind.CG_ERRORS, RowKind.CG_INTERNAL),
    (GenerationStrategyKind.EIGENVECTOR_FORWARD, RowKind.STANDARD),
    (GenerationStrategyKind.EIGENVECTOR_INVERSE, RowKind.STANDARD),
    (GenerationStrategyKind.GAUSSIAN_FORWARD, RowKind.STANDARD),
    (GenerationStrategyKind.GAUSSIAN_INVERSE, RowKind.STANDARD),
    (GenerationStrategyKind.UNIFORM_FORWARD, RowKind.STANDARD),
    (GenerationStrategyKind.UNIFORM_INVERSE, RowKind.STANDARD),
    (GenerationStrategyKind.CONSTANT_FORWARD, RowKind.STANDARD),
    (GenerationStrategyKind.CONSTANT_INVERSE, RowKind.STANDARD),
    (GenerationStrategyKind.NEUTRAL_ONES, RowKind.STANDARD),
    (GenerationStrategyKind.JACOBI_PROBES, RowKind.STANDARD),
    (GenerationStrategyKind.SINUSOIDAL_FIELD, RowKind.STANDARD),
]
"""The CG trajectory strategies are CG_INTERNAL; every other strategy draws external (b, x) pairs."""


def test_every_strategy_kind_is_classified() -> None:
    """A new strategy kind must be added to the table above with its row kind."""
    classified = [(kind, classify_strategy_row_kind(kind)) for kind in GenerationStrategyKind]
    assert classified == _EXPECTED_ROW_KINDS
