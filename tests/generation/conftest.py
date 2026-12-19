"""Shared fixtures for generation tests."""

from __future__ import annotations

from tests import generation_support
from tests.fakes import archive_source as in_memory_archive

# Re-exported so these tests share the fixtures with tests/io/generation.
residual_solver = generation_support.residual_solver
solver_overrides = generation_support.solver_overrides
warning_messages = generation_support.warning_messages
solution_block = generation_support.solution_block
archive_source = in_memory_archive.archive_source
matrix_readers = in_memory_archive.matrix_readers
open_binding_stream = generation_support.open_binding_stream
