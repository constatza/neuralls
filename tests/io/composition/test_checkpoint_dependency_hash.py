"""Tests for `checkpoint_digests`: the checkpoint-content part of a comparison's identity."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.assignments.comparison_resolution import (
    checkpoint_digests,
)
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A checkpoint file."""
    path = tmp_path / "a" / "model.ckpt"
    path.parent.mkdir()
    path.write_bytes(b"weights-v1")
    return path


@pytest.fixture
def same_bytes_elsewhere(tmp_path: Path) -> Path:
    """Identical bytes at another location (a re-leased temp copy)."""
    path = tmp_path / "b" / "copy.ckpt"
    path.parent.mkdir()
    path.write_bytes(b"weights-v1")
    return path


@pytest.fixture
def retrained(tmp_path: Path) -> Path:
    """A retrained checkpoint with different bytes."""
    path = tmp_path / "c" / "model.ckpt"
    path.parent.mkdir()
    path.write_bytes(b"weights-v2")
    return path


def _resolved(
    path: Path, *, run_id: str = "run-1", assignment: str | None = None
) -> NeuralPreconditionerConfig:
    """A NeuralPreconditionerConfig as it looks after model resolution has run.

    Its name derives from the assignment when one is given, else from the checkpoint's stem.
    """
    spec = NeuralPreconditionerConfig(checkpoint_path=path, assignment=assignment)
    return spec.model_copy(update={"resolved_checkpoint_path": path, "resolved_run_id": run_id})


@pytest.mark.parametrize(
    ("other_fixture", "other_run_id", "other_assignment"),
    [
        ("same_bytes_elsewhere", "run-1", None),
        ("checkpoint", "run-2", None),
        ("checkpoint", "run-1", "renamed"),
    ],
    ids=["same-bytes-at-another-path", "same-file-from-another-run", "renamed-method"],
)
def test_identical_bytes_give_the_same_digests(
    request: pytest.FixtureRequest,
    checkpoint: Path,
    other_fixture: str,
    other_run_id: str,
    other_assignment: str | None,
) -> None:
    """Identity follows checkpoint content, never the leased temp path, the run id or the name."""
    other: Path = request.getfixturevalue(other_fixture)

    assert checkpoint_digests([_resolved(checkpoint)]) == checkpoint_digests(
        [_resolved(other, run_id=other_run_id, assignment=other_assignment)]
    )


def test_different_bytes_change_the_digests(checkpoint: Path, retrained: Path) -> None:
    """A retrained model with different weights changes the identity."""
    assert checkpoint_digests([_resolved(checkpoint)]) != checkpoint_digests([_resolved(retrained)])


def test_non_checkpoint_specs_contribute_nothing() -> None:
    """Static preconditioners have no checkpoint dependency."""
    spec = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    assert checkpoint_digests([spec]) == {}
