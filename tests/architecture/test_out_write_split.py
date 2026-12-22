"""Stage outs are written by the writer their location calls for.

A checkout out is written through `write_checkout_text`, a temporary file renamed into place,
so an interrupted run never leaves a torn file. A share-root out is overwritten in place
through `write_share_text` (or, for a binary member, its own in-place write): the data-root
share refuses to rename over or delete a file a past run opened, so a share-root writer renames
nothing.
"""

from __future__ import annotations

import ast
from enum import StrEnum
from pathlib import Path

import pytest
from tests.architecture_support import REPO_ROOT, parsed

_STORAGE = REPO_ROOT / "src" / "neuralls" / "platform" / "storage"
_REPORTING = REPO_ROOT / "src" / "neuralls" / "platform" / "reporting"
_CHECKOUT_WRITER = "write_checkout_text"
_RENAMES = frozenset({"replace", "rename", _CHECKOUT_WRITER})
_DIRECT_TEXT_WRITES = frozenset({"write_text", "write_bytes"})


class _OutRoot(StrEnum):
    CHECKOUT = "checkout"
    SHARE = "share"


_OUT_WRITERS = {
    _REPORTING / "result_directory.py": _OutRoot.CHECKOUT,
    _STORAGE / "trained_model.py": _OutRoot.CHECKOUT,
    _STORAGE / "generation_timing.py": _OutRoot.CHECKOUT,
    _STORAGE / "split_store.py": _OutRoot.SHARE,
    _STORAGE / "manifest_io.py": _OutRoot.SHARE,
    _STORAGE / "family_members.py": _OutRoot.SHARE,
}


def _called_names(source: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(parsed(source)):
        match node:
            case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)):
                names.add(name)
            case _:
                pass
    return names


@pytest.mark.parametrize(
    ("source", "root"), _OUT_WRITERS.items(), ids=[path.stem for path in _OUT_WRITERS]
)
def test_an_out_writer_uses_the_writer_of_its_root(source: Path, root: _OutRoot) -> None:
    called = _called_names(source)
    match root:
        case _OutRoot.CHECKOUT:
            assert (_CHECKOUT_WRITER in called, called & _DIRECT_TEXT_WRITES) == (True, set())
        case _OutRoot.SHARE:
            assert called & (_RENAMES | _DIRECT_TEXT_WRITES) == set()
