"""The canonical digest ignores ordering and cosmetic fields and rejects types it cannot hash."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.shared.digest import MalformedDigestError, canonical_digest, parse_digest
from tests.digest_support import (
    CosmeticDataclass,
    CosmeticModel,
    DefaultModel,
    InputModel,
    Unknown,
    UnmarkedPathModel,
)


def test_digest_format() -> None:
    assert canonical_digest(1).startswith("sha256:")
    assert len(canonical_digest(1)) == len("sha256:") + 64


def test_a_stored_digest_reads_back() -> None:
    digest = canonical_digest({"a": 1})

    assert parse_digest(str(digest)) == digest


@pytest.mark.parametrize("text", ["sha256:" + "A" * 64, "md5:" + "a" * 32, "a" * 64])
def test_a_malformed_stored_digest_is_refused(text: str) -> None:
    with pytest.raises(MalformedDigestError) as raised:
        parse_digest(text)

    assert raised.value.text == text


def test_dict_key_order_independent() -> None:
    assert canonical_digest({"a": 1, "b": [1, 2]}) == canonical_digest({"b": [1, 2], "a": 1})


def test_set_order_independent() -> None:
    assert canonical_digest({3, 1, 2}) == canonical_digest(frozenset({2, 3, 1}))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_float_raises(bad: float) -> None:
    with pytest.raises(ValueError):
        canonical_digest({"x": bad})


def test_unknown_type_raises() -> None:
    with pytest.raises(TypeError):
        canonical_digest(Unknown())


def test_unmarked_path_raises() -> None:
    with pytest.raises(TypeError):
        canonical_digest(UnmarkedPathModel(path=Path("workspace")))
    with pytest.raises(TypeError):
        canonical_digest({"p": Path("workspace")})


@pytest.mark.parametrize("model", [CosmeticModel, CosmeticDataclass], ids=["pydantic", "dataclass"])
def test_cosmetic_field_is_excluded_from_the_digest(
    model: type[CosmeticModel | CosmeticDataclass],
) -> None:
    assert canonical_digest(model(label="a")) == canonical_digest(model(label="b"))
    assert canonical_digest(model(value=1)) != canonical_digest(model(value=2))


def test_input_none_stays_none() -> None:
    assert canonical_digest(InputModel()) == canonical_digest(InputModel(data=None, config=None))


def test_default_values_are_included() -> None:
    assert canonical_digest(DefaultModel()) == canonical_digest(DefaultModel(threshold=0.0))
    assert canonical_digest(DefaultModel()) != canonical_digest(DefaultModel(threshold=0.5))
