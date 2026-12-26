"""The code a pipeline stage runs: the file-level import closure of its entry modules.

A stage reruns when code it imports changes, and only then. Declaring source directories as
deps would not do: nearly every closure reaches across the package, so each would collapse to
the package root and any edit would rerun every stage. The closure is read from the source with
``ast`` (no module is imported and no tool is spawned), and each module is identified by a
digest of its syntax tree without docstrings, so a comment, formatting or docstring edit leaves
every digest unchanged.

``code_closure`` is pure over a ``SourceTree``; ``read_source_tree`` is the shell that reads one
from a package directory.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import NewType, assert_never

from neuralls.shared.digest import Digest, Json, text_digest

ModuleName = NewType("ModuleName", str)
"""A dotted module name, e.g. ``neuralls.composition.work.train``."""

_SEPARATOR = "."
_PACKAGE_INIT = "__init__"
_SOURCE_GLOB = "*.py"
_STAR = "*"
_TYPE_CHECKING = "TYPE_CHECKING"
_TYPING = "typing"
_MODULES_KEY = "modules"


class ModuleKind(Enum):
    """Whether a module is a package (its ``__init__.py``) or a plain module.

    A relative import is resolved from the importer's package: a package's own name, a plain
    module's parent.
    """

    PACKAGE = auto()
    MODULE = auto()


@dataclass(frozen=True, slots=True)
class SourceModule:
    """The source of one module.

    Attributes:
        kind: Package or plain module.
        text: The module's source text.
    """

    kind: ModuleKind
    text: str


@dataclass(frozen=True, slots=True)
class SourceTree:
    """The modules of one top-level package; imports outside it are not followed.

    Attributes:
        package: The top-level package name, e.g. ``neuralls``.
        modules: Every module of the package by name, packages included.
    """

    package: str
    modules: Mapping[ModuleName, SourceModule]


@dataclass(frozen=True, slots=True)
class ModuleDigest:
    """One module of a closure and the digest of its docstring-free syntax tree.

    Attributes:
        module: The module.
        digest: ``sha256`` of the module's ``ast.dump`` with docstrings removed.
    """

    module: ModuleName
    digest: Digest


@dataclass(frozen=True, slots=True)
class CodeClosure:
    """The modules a stage can execute, each with its digest.

    Attributes:
        modules: One entry per module, sorted by module name.
    """

    modules: tuple[ModuleDigest, ...]


class UnknownEntryModuleError(ValueError):
    """An entry module that is not in the source tree.

    Attributes:
        module: The entry module.
    """

    def __init__(self, module: str) -> None:
        super().__init__(f"Entry module {module!r} is not in the source tree.")
        self.module = module


class UnresolvedImportError(ValueError):
    """An import of a module of the package that is not in the source tree.

    Raised rather than skipped: a misread import would silently drop a dependency, and the
    stage would not rerun when that module changes.

    Attributes:
        importer: The importing module.
        target: The module it imports.
    """

    def __init__(self, importer: ModuleName, target: str) -> None:
        super().__init__(f"{importer!r} imports {target!r}, which is not in the source tree.")
        self.importer = importer
        self.target = target


class RelativeImportBeyondPackageError(ValueError):
    """A relative import that climbs above the top-level package.

    Attributes:
        importer: The importing module.
        level: The number of leading dots.
    """

    def __init__(self, importer: ModuleName, level: int) -> None:
        super().__init__(f"{importer!r} has a level-{level} relative import above its package.")
        self.importer = importer
        self.level = level


@dataclass(frozen=True, slots=True)
class _ModuleImports:
    """The modules one module's imports name.

    Attributes:
        required: Modules that must exist: ``import x.y`` and the ``x`` of ``from x import y``.
        candidates: Names that are modules only if the tree has them: the ``x.y`` of
            ``from x import y``, where ``y`` may be a submodule or an attribute of ``x``.
    """

    required: frozenset[str]
    candidates: frozenset[str]


def _is_type_checking_guard(test: ast.expr) -> bool:
    match test:
        case ast.Name(id=name):
            return name == _TYPE_CHECKING
        case ast.Attribute(value=ast.Name(id=owner), attr=attr):
            return owner == _TYPING and attr == _TYPE_CHECKING
        case _:
            return False


def _runtime_import_nodes(tree: ast.Module) -> Iterator[ast.Import | ast.ImportFrom]:
    """Every import statement that can run, function-local ones included.

    The body of ``if TYPE_CHECKING:`` is skipped (its ``else`` is not): it never runs, so a
    module it alone names is not executed by the stage.
    """
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        match node:
            case ast.Import() | ast.ImportFrom():
                yield node
            case ast.If(test=test, orelse=orelse) if _is_type_checking_guard(test):
                pending.extend(orelse)
            case _:
                pending.extend(ast.iter_child_nodes(node))


def _from_base(importer: ModuleName, kind: ModuleKind, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    match kind:
        case ModuleKind.PACKAGE:
            package = importer.split(_SEPARATOR)
        case ModuleKind.MODULE:
            package = importer.split(_SEPARATOR)[:-1]
        case unreachable:
            assert_never(unreachable)
    climbed = len(package) - (node.level - 1)
    if climbed < 1:
        raise RelativeImportBeyondPackageError(importer, node.level)
    base = package[:climbed]
    if node.module is not None:
        base.extend(node.module.split(_SEPARATOR))
    return _SEPARATOR.join(base)


def _module_imports(importer: ModuleName, kind: ModuleKind, tree: ast.Module) -> _ModuleImports:
    required: set[str] = set()
    candidates: set[str] = set()
    for node in _runtime_import_nodes(tree):
        match node:
            case ast.Import(names=aliases):
                required.update(alias.name for alias in aliases)
            case ast.ImportFrom(names=aliases):
                base = _from_base(importer, kind, node)
                required.add(base)
                candidates.update(
                    f"{base}{_SEPARATOR}{alias.name}" for alias in aliases if alias.name != _STAR
                )
    return _ModuleImports(frozenset(required), frozenset(candidates))


def _strip_docstrings(tree: ast.Module) -> ast.Module:
    """Drop the module, class and function docstrings of ``tree`` in place."""
    for node in ast.walk(tree):
        match node:
            case ast.Module() | ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef():
                match node.body:
                    case [ast.Expr(value=ast.Constant(value=str())), *rest]:
                        node.body = rest
                    case _:
                        pass
            case _:
                pass
    return tree


def _ancestors(module: str) -> Iterator[str]:
    parts = module.split(_SEPARATOR)
    for end in range(1, len(parts)):
        yield _SEPARATOR.join(parts[:end])


def _in_package(name: str, package: str) -> bool:
    return name.split(_SEPARATOR, 1)[0] == package


def code_closure(tree: SourceTree, entries: Sequence[ModuleName]) -> CodeClosure:
    """Return the import closure of ``entries`` within ``tree.package``.

    A module's dependencies are the modules its runtime imports name (absolute and relative,
    function-local included, ``if TYPE_CHECKING:`` excluded; ``from x import y`` names ``x.y``
    when the tree has it) and the packages above it, whose ``__init__`` runs on its import.

    Args:
        tree: The package's sources.
        entries: The modules the stage starts from.

    Returns:
        The closure, one digest per module, sorted by module name.

    Raises:
        UnknownEntryModuleError: When an entry is not in ``tree``.
        UnresolvedImportError: When an import names a module of the package not in ``tree``.
        RelativeImportBeyondPackageError: When a relative import climbs above the package.
    """
    for entry in entries:
        if entry not in tree.modules:
            raise UnknownEntryModuleError(entry)
    digests: dict[ModuleName, Digest] = {}
    pending = list(entries)
    while pending:
        name = pending.pop()
        if name in digests:
            continue
        source = tree.modules[name]
        syntax = ast.parse(source.text, filename=name)
        imports = _module_imports(name, source.kind, syntax)
        digests[name] = text_digest(ast.dump(_strip_docstrings(syntax)))
        for target in sorted(imports.required):
            if not _in_package(target, tree.package):
                continue
            if target not in tree.modules:
                raise UnresolvedImportError(name, target)
            pending.append(ModuleName(target))
        pending.extend(
            ModuleName(candidate)
            for candidate in sorted(imports.candidates)
            if candidate in tree.modules
        )
        pending.extend(
            ModuleName(ancestor) for ancestor in _ancestors(name) if ancestor in tree.modules
        )
    return CodeClosure(tuple(ModuleDigest(module, digests[module]) for module in sorted(digests)))


def code_closure_document(closure: CodeClosure) -> Mapping[str, Json]:
    """Return the ``pipeline/code/<kind>.toml`` document of ``closure``.

    Args:
        closure: A stage kind's closure.

    Returns:
        ``{"modules": {module: digest}}`` in module order.
    """
    return {_MODULES_KEY: {entry.module: entry.digest for entry in closure.modules}}


def read_source_tree(package_dir: Path) -> SourceTree:
    """Read every ``.py`` file under ``package_dir`` as a ``SourceTree``.

    Args:
        package_dir: The top-level package directory; its name is the package name.

    Returns:
        The tree, ``<dir>/__init__.py`` read as package ``<dir>``.
    """
    package = package_dir.name
    modules: dict[ModuleName, SourceModule] = {}
    for path in sorted(package_dir.rglob(_SOURCE_GLOB)):
        parts = (package, *path.relative_to(package_dir).with_suffix("").parts)
        match parts:
            case (*package_parts, last) if last == _PACKAGE_INIT:
                name, kind = _SEPARATOR.join(package_parts), ModuleKind.PACKAGE
            case _:
                name, kind = _SEPARATOR.join(parts), ModuleKind.MODULE
        modules[ModuleName(name)] = SourceModule(kind, path.read_text(encoding="utf-8"))
    return SourceTree(package, modules)
