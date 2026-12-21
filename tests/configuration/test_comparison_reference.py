"""Explicit comparison-reference configuration and resolution."""

from __future__ import annotations

import pytest

from neuralls.domain.benchmarking.selection import (
    ReferenceUnavailable,
    resolve_reference_selection,
    validate_reference_preconditioner,
)
from neuralls.shared.types import PreconditionerName


def test_static_reference_validation_names_available_methods() -> None:
    with pytest.raises(ValueError):
        validate_reference_preconditioner("amg", ("identity", "jacobi"))


def test_runtime_resolution_skip_does_not_fallback_to_observed_method() -> None:
    selection = resolve_reference_selection(
        "amg",
        ("jacobi",),
        skipped={"amg": "checkpoint not found"},
    )

    assert isinstance(selection, ReferenceUnavailable)
    assert selection.name == PreconditionerName("amg")
    assert selection.reason == "checkpoint not found"
