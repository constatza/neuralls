"""Characterization tests for the shared reporting JSON coercion helper.

`platform/reporting/artifacts.py` and `platform/reporting/comparison_inputs.py`
each used to carry their own near-identical dataclass/Path/Enum/dict/list
coercion. These pin the union of both behaviors that the merged helper must
keep — in particular `RowKind`'s custom ``__str__`` (an int enum that must
serialize as its lowercase name, not its integer value).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from neuralls.platform.reporting.serialization import to_json_primitive
from neuralls.shared.types import ComparisonRhsSourceKind, RowKind


@dataclass(frozen=True)
class _Leaf:
    """A nested dataclass exercising recursive coercion."""

    path: Path
    count: int


@dataclass(frozen=True)
class _Node:
    """A dataclass holding another dataclass plus a collection."""

    leaf: _Leaf
    labels: tuple[str, ...]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        *((primitive, primitive) for primitive in (None, True, False, 0, 3, 1.5, "text")),
        (Path("figures") / "convergence.png", "figures/convergence.png"),
        (ComparisonRhsSourceKind.RAW_LHS, "raw_lhs"),
        # RowKind is an int enum with a custom __str__: its name, never its int value.
        (RowKind.CG_INTERNAL, "cg_internal"),
        ({1: Path("a.npy"), "b": RowKind.STANDARD}, {"1": "a.npy", "b": "standard"}),
        ((Path("a"), [Path("b")]), ["a", ["b"]]),
        (
            _Node(leaf=_Leaf(path=Path("figures/convergence.png"), count=3), labels=("a", "b")),
            {"leaf": {"path": "figures/convergence.png", "count": 3}, "labels": ["a", "b"]},
        ),
    ],
    ids=[
        "none",
        "true",
        "false",
        "zero",
        "int",
        "float",
        "str",
        "path-as-posix",
        "str-enum-value",
        "int-enum-own-str",
        "dict-keys-stringified",
        "lists-and-tuples",
        "nested-dataclass",
    ],
)
def test_a_value_is_coerced_to_its_json_primitive(value: object, expected: object) -> None:
    assert to_json_primitive(value) == expected


def test_unsupported_values_are_rejected() -> None:
    with pytest.raises(TypeError):
        to_json_primitive(object())
