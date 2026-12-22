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


def test_a_value_is_coerced_to_its_json_primitive() -> None:
    values = {
        "primitives": (None, True, False, 0, 3, 1.5, "text"),
        "path-as-posix": Path("figures") / "convergence.png",
        "str-enum-value": ComparisonRhsSourceKind.RAW_LHS,
        # RowKind is an int enum with a custom __str__: its name, never its int value.
        "int-enum-own-str": RowKind.CG_INTERNAL,
        "dict-keys-stringified": {1: Path("a.npy"), "b": RowKind.STANDARD},
        "lists-and-tuples": (Path("a"), [Path("b")]),
        "nested-dataclass": _Node(
            leaf=_Leaf(path=Path("figures/convergence.png"), count=3), labels=("a", "b")
        ),
    }

    assert to_json_primitive(values) == {
        "primitives": [None, True, False, 0, 3, 1.5, "text"],
        "path-as-posix": "figures/convergence.png",
        "str-enum-value": "raw_lhs",
        "int-enum-own-str": "cg_internal",
        "dict-keys-stringified": {"1": "a.npy", "b": "standard"},
        "lists-and-tuples": ["a", ["b"]],
        "nested-dataclass": {
            "leaf": {"path": "figures/convergence.png", "count": 3},
            "labels": ["a", "b"],
        },
    }


def test_unsupported_values_are_rejected() -> None:
    with pytest.raises(TypeError):
        to_json_primitive(object())
