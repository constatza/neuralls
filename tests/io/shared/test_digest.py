"""Tests for ``neuralls.shared.digest``."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuralls.shared import digest as digest_module
from neuralls.shared.digest import (
    array_digest,
    canonical_digest,
    content_digest,
    digest_memo,
    toml_digest,
)
from tests.digest_support import (
    InputModel,
)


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


@pytest.mark.parametrize(
    ("first", "second"), [("file_a", "file_b"), ("dir_a", "dir_b")], ids=["file", "directory"]
)
def test_content_digest_is_path_independent(
    request: pytest.FixtureRequest, first: str, second: str
) -> None:
    assert content_digest(request.getfixturevalue(first)) == content_digest(
        request.getfixturevalue(second)
    )


def test_content_digest_directory_changes_on_nested_edit(dir_a: Path) -> None:
    before = content_digest(dir_a)
    (dir_a / "nested" / "deep" / "c.bin").write_bytes(b"changed")
    assert content_digest(dir_a) != before


def test_content_digest_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        content_digest(tmp_path / "missing")


def test_toml_digest_ignores_comments_whitespace_and_order(
    toml_pair: tuple[Path, Path],
) -> None:
    first, second = toml_pair
    assert toml_digest(first) == toml_digest(second)


def test_toml_digest_changes_on_value_change(simple_toml: Path) -> None:
    before = toml_digest(simple_toml)
    simple_toml.write_text("x = 2\n", encoding="utf-8")
    assert toml_digest(simple_toml) != before


def test_toml_digest_follows_referenced_toml(toml_main: Path) -> None:
    before = toml_digest(toml_main)
    (toml_main.parent / "child.toml").write_text('lr = 0.2\nname = "child"\n', encoding="utf-8")
    assert toml_digest(toml_main) != before


def test_toml_digest_cycle_raises(toml_cycle: Path) -> None:
    with pytest.raises(ValueError):
        toml_digest(toml_cycle)


def test_input_data_hashed_by_content(dir_a: Path, dir_b: Path) -> None:
    assert canonical_digest(InputModel(data=dir_a)) == canonical_digest(InputModel(data=dir_b))
    before = canonical_digest(InputModel(data=dir_a))
    (dir_a / "a.bin").write_bytes(b"edited")
    assert canonical_digest(InputModel(data=dir_a)) != before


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


def test_array_digest_is_chunk_size_independent(
    sample_array: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming in tiny chunks yields the same digest as one pass."""
    whole = array_digest(sample_array)
    monkeypatch.setattr(digest_module, "_ARRAY_CHUNK_BYTES", 100)
    assert array_digest(sample_array) == whole


def test_array_digest_detects_value_dtype_and_shape_changes(sample_array: np.ndarray) -> None:
    """Any change to values, dtype or shape changes the digest."""
    base = array_digest(sample_array)
    edited = sample_array.copy()
    edited[3, 2] += 1e-12
    assert array_digest(edited) != base
    assert array_digest(sample_array.astype(np.float32)) != base
    assert array_digest(sample_array.reshape(20, 12)) != base


def test_array_digest_handles_scalars_and_big_endian(sample_array: np.ndarray) -> None:
    """0-d arrays hash, and byte order does not matter."""
    assert array_digest(np.asarray(3.5)) == array_digest(np.asarray(3.5))
    assert array_digest(sample_array.astype(">f8")) == array_digest(sample_array)


@pytest.fixture
def hash_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    real = digest_module._hash_file

    def counting(path: Path) -> str:
        calls.append(path)
        return real(path)

    monkeypatch.setattr(digest_module, "_hash_file", counting)
    return calls


def test_digest_memo_rehashes_a_changed_file(tmp_path: Path, hash_calls: list[Path]) -> None:
    file = tmp_path / "weights.bin"
    file.write_bytes(b"payload")

    with digest_memo():
        before = content_digest(file)
        file.write_bytes(b"payload, retrained")
        after = content_digest(file)

    assert before != after
    assert len(hash_calls) == 2


@pytest.mark.parametrize(
    ("scope", "expected_hashes"),
    [(digest_memo, 1), (nullcontext, 2)],
    ids=["inside-memo-scope", "outside-any-scope"],
)
def test_an_unchanged_file_is_hashed_once_only_inside_a_memo_scope(
    tmp_path: Path,
    hash_calls: list[Path],
    scope: Callable[[], AbstractContextManager[object]],
    expected_hashes: int,
) -> None:
    file = tmp_path / "weights.bin"
    file.write_bytes(b"payload")

    with scope():
        first = content_digest(file)
        second = content_digest(file)

    assert first == second
    assert len(hash_calls) == expected_hashes
