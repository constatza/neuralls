"""The import closure of a stage's entry modules and its per-module digests, on in-memory sources."""

from __future__ import annotations

import pytest

from neuralls.composition.pipeline.code_closure import (
    ModuleKind,
    ModuleName,
    SourceModule,
    SourceTree,
    UnresolvedImportError,
    code_closure,
)

_PACKAGES = ("neuralls", "neuralls.pkg")


def _tree(modules: dict[str, str]) -> SourceTree:
    """The package ``neuralls`` with subpackage ``neuralls.pkg`` (both empty) plus ``modules``."""
    sources = {ModuleName(name): SourceModule(ModuleKind.PACKAGE, "") for name in _PACKAGES}
    sources |= {
        ModuleName(name): SourceModule(
            ModuleKind.PACKAGE if name in _PACKAGES else ModuleKind.MODULE, text
        )
        for name, text in modules.items()
    }
    return SourceTree("neuralls", sources)


def _closure_names(tree: SourceTree, entry: str) -> set[str]:
    return {item.module for item in code_closure(tree, [ModuleName(entry)]).modules}


@pytest.mark.parametrize(
    ("modules", "entry", "expected"),
    [
        pytest.param(
            {
                "neuralls.pkg.a": "from .b import f\nfrom .. import top\n",
                "neuralls.pkg.b": "",
                "neuralls.top": "",
                "neuralls.pkg": "from . import c\n",
                "neuralls.pkg.c": "",
            },
            "neuralls.pkg.a",
            {
                "neuralls",
                "neuralls.top",
                "neuralls.pkg",
                "neuralls.pkg.a",
                "neuralls.pkg.b",
                "neuralls.pkg.c",
            },
            id="relative-from-module-and-package",
        ),
        pytest.param(
            {
                "neuralls.a": (
                    "from typing import TYPE_CHECKING\nimport typing\n"
                    "if TYPE_CHECKING:\n    import neuralls.hidden\nelse:\n    import neuralls.b\n"
                    "if typing.TYPE_CHECKING:\n    import neuralls.hidden\n"
                ),
                "neuralls.b": "",
                "neuralls.hidden": "",
            },
            "neuralls.a",
            {"neuralls", "neuralls.a", "neuralls.b"},
            id="type-checking-excluded",
        ),
    ],
)
def test_closure_follows_runtime_imports(
    modules: dict[str, str], entry: str, expected: set[str]
) -> None:
    assert _closure_names(_tree(modules), entry) == expected


_BASE = '''"""Module doc."""


class Solver:
    """Class doc."""

    def run(self, x):
        """Method doc."""
        return x + 1  # comment
'''


def test_digest_ignores_comments_formatting_and_docstrings() -> None:
    edits = {
        "comment": _BASE.replace("# comment", "# other comment"),
        "formatting": _BASE.replace("x + 1", "(x+1)"),
        "method-docstring": _BASE.replace("Method doc.", "Method doc, reworded."),
        "module-docstring-removed": _BASE.replace('"""Module doc."""\n', ""),
        "code": _BASE.replace("x + 1", "x + 2"),
    }
    base = code_closure(_tree({"neuralls.a": _BASE}), [ModuleName("neuralls.a")])

    assert {
        name: code_closure(_tree({"neuralls.a": edited}), [ModuleName("neuralls.a")]) == base
        for name, edited in edits.items()
    } == {
        "comment": True,
        "formatting": True,
        "method-docstring": True,
        "module-docstring-removed": True,
        "code": False,
    }


def test_import_of_missing_package_module_is_an_error() -> None:
    tree = _tree({"neuralls.a": "import neuralls.gone\n"})
    with pytest.raises(UnresolvedImportError) as raised:
        code_closure(tree, [ModuleName("neuralls.a")])
    assert (raised.value.importer, raised.value.target) == ("neuralls.a", "neuralls.gone")
