"""Shared fixtures for generation tests."""

from __future__ import annotations

from tests import generation_support

# Re-exported so these tests share the fixtures with tests/io/generation.
residual_solver = generation_support.residual_solver
solver_overrides = generation_support.solver_overrides
warning_messages = generation_support.warning_messages
solution_block = generation_support.solution_block
