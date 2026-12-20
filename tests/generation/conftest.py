"""Shared fixtures for generation tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from neuralls.domain.generation.bindings import SystemBinding
from neuralls.domain.generation.specs import MixtureSpec
from tests import densify_support, generation_support
from tests.fakes import archive_source as in_memory_archive

# Re-exported so these tests share the fixtures with tests/io/generation.
residual_solver = generation_support.residual_solver
solver_overrides = generation_support.solver_overrides
warning_messages = generation_support.warning_messages
solution_block = generation_support.solution_block
archive_source = in_memory_archive.archive_source
matrix_readers = in_memory_archive.matrix_readers
open_binding_stream = generation_support.open_binding_stream
# Re-exported so these tests share the densify counter with tests/io/generation.
toarray_calls = densify_support.toarray_calls


@pytest.fixture
def make_bindings() -> Callable[[int, int], list[SystemBinding]]:
    """Build bindings for ``num_matrices`` matrices with ``per_matrix`` bindings each.

    Matrix ``m`` owns the consecutive binding positions it is given, so the
    returned list is ordered by matrix.
    """

    def _build(num_matrices: int, per_matrix: int) -> list[SystemBinding]:
        return [
            SystemBinding(sample_id=m * per_matrix + k, matrix_sample_id=m)
            for m in range(num_matrices)
            for k in range(per_matrix)
        ]

    return _build


@pytest.fixture
def make_mixture() -> Callable[..., MixtureSpec]:
    """Build a single-strategy ``MixtureSpec``, optionally overriding the solutions glob."""

    def _build(strategy: str, count: int, *, glob: str | None = None) -> MixtureSpec:
        overrides = {strategy: {"solutions_glob": glob}} if glob is not None else None
        return MixtureSpec(counts={strategy: count}, seed=0, strategy_overrides=overrides)

    return _build
