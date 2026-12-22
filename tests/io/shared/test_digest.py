"""Tests for ``neuralls.shared.digest``, and for the array digest tests compare datasets by."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuralls.shared.digest import (
    canonical_digest,
    content_digest,
    toml_digest,
)
from tests.digest_support import InputModel, array_digest


@pytest.fixture
def file_a(tmp_path: Path) -> Path:
    path = tmp_path / "x" / "f.bin"
    path.parent.mkdir()
    path.write_bytes(b"same")
    return path


@pytest.fixture
def file_b(tmp_path: Path) -> Path:
    path = tmp_path / "y" / "renamed.bin"
    path.parent.mkdir()
    path.write_bytes(b"same")
    return path


def test_content_digest_hashes_content_not_paths(
    file_a: Path, file_b: Path, dir_a: Path, dir_b: Path
) -> None:
    assert content_digest(file_a) == content_digest(file_b)
    assert content_digest(dir_a) == content_digest(dir_b)
    (dir_a / "nested" / "deep" / "c.bin").write_bytes(b"changed")
    assert content_digest(dir_a) != content_digest(dir_b)


def test_toml_digest_ignores_comments_whitespace_and_order(
    toml_pair: tuple[Path, Path],
) -> None:
    first, second = toml_pair
    assert toml_digest(first) == toml_digest(second)


def test_toml_digest_follows_referenced_toml(toml_main: Path) -> None:
    before = toml_digest(toml_main)
    (toml_main.parent / "child.toml").write_text('lr = 0.2\nname = "child"\n', encoding="utf-8")
    assert toml_digest(toml_main) != before


def test_input_config_hashed_semantically(toml_main: Path) -> None:
    before = canonical_digest(InputModel(config=toml_main))
    toml_main.write_text('epochs = 3\n\nprofile = "child.toml"  # moved\n', encoding="utf-8")
    assert canonical_digest(InputModel(config=toml_main)) == before
    toml_main.write_text('profile = "child.toml"\nepochs = 4\n', encoding="utf-8")
    assert canonical_digest(InputModel(config=toml_main)) != before


def test_array_digest_is_storage_format_independent(
    sample_array: np.ndarray, stored_arrays: dict[str, object]
) -> None:
    """npy, HDF5 and zarr copies of one array share a logical digest."""
    digests = {array_digest(array) for array in (sample_array, *stored_arrays.values())}
    assert len(digests) == 1
