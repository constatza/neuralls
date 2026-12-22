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
                "neuralls.a": "from neuralls.pkg import sub, name\nimport numpy\n",
                "neuralls.pkg.sub": "",
                "neuralls.pkg.other": "",
            },
            "neuralls.a",
            {"neuralls", "neuralls.a", "neuralls.pkg", "neuralls.pkg.sub"},
            id="from-package-import-submodule",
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
        pytest.param(
            {
                "neuralls.a": "def run():\n    from neuralls.b import go\n    return go()\n",
                "neuralls.b": "",
            },
            "neuralls.a",
            {"neuralls", "neuralls.a", "neuralls.b"},
            id="function-local",
        ),
        pytest.param(
            {
                "neuralls.a": "import neuralls.b\n",
                "neuralls.b": "from neuralls import a\n",
                "neuralls.c": "",
            },
            "neuralls.a",
            {"neuralls", "neuralls.a", "neuralls.b"},
            id="cycle",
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


@pytest.mark.parametrize(
    ("edited", "same"),
    [
        pytest.param(_BASE.replace("# comment", "# other comment"), True, id="comment"),
        pytest.param(_BASE.replace("x + 1", "(x+1)"), True, id="formatting"),
        pytest.param(
            _BASE.replace("Method doc.", "Method doc, reworded."), True, id="method-docstring"
        ),
        pytest.param(_BASE.replace('"""Module doc."""\n', ""), True, id="module-docstring-removed"),
        pytest.param(_BASE.replace("x + 1", "x + 2"), False, id="code"),
    ],
)
def test_digest_ignores_comments_formatting_and_docstrings(edited: str, same: bool) -> None:
    base = code_closure(_tree({"neuralls.a": _BASE}), [ModuleName("neuralls.a")])
    after = code_closure(_tree({"neuralls.a": edited}), [ModuleName("neuralls.a")])
    assert (base == after) is same


def test_import_of_missing_package_module_is_an_error() -> None:
    tree = _tree({"neuralls.a": "import neuralls.gone\n"})
    with pytest.raises(UnresolvedImportError) as raised:
        code_closure(tree, [ModuleName("neuralls.a")])
    assert (raised.value.importer, raised.value.target) == ("neuralls.a", "neuralls.gone")
