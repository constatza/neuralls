"""Text I/O names its encoding, and every text write in the package names its newline.

Windows defaults text I/O to cp1252, so every text read or write must name its encoding. It
also translates ``\\n`` to ``\\r\\n`` on write, and DVC hashes a stage out's raw bytes, so every
text write under ``src`` and ``scripts`` names ``newline=`` as well. Test fixtures write no
stage out, so they need not.
"""

from __future__ import annotations

import ast
from collections.abc import Callable

from tests.architecture_support import REPO_ROOT, parsed

_ROOTS = ("src", "tests", "scripts")
_WRITING_ROOTS = ("src", "scripts")
_PATH_TEXT_METHODS = {"read_text", "write_text"}
_BINARY_MODE_FLAG = "b"
_WRITE_MODE_FLAGS = frozenset("wax+")


def _open_mode(call: ast.Call) -> str | None:
    """The literal mode of an ``open(path, mode)`` or ``io.open`` call, if it is one."""
    mode = call.args[1] if len(call.args) > 1 else None
    mode = next((k.value for k in call.keywords if k.arg == "mode"), mode)
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return mode.value
    return None


def _is_builtin_open(call: ast.Call) -> bool:
    match call.func:
        case ast.Name(id="open") | ast.Attribute(value=ast.Name(id="io"), attr="open"):
            return True
        case _:
            return False


def _is_binary_open(call: ast.Call) -> bool:
    mode = _open_mode(call)
    return mode is not None and _BINARY_MODE_FLAG in mode


def _is_unencoded_text_io(call: ast.Call) -> bool:
    if any(keyword.arg == "encoding" for keyword in call.keywords):
        return False
    match call.func:
        case ast.Attribute(attr=attr) if attr in _PATH_TEXT_METHODS:
            return True
        case _:
            return _is_builtin_open(call) and not _is_binary_open(call)


def _is_text_write_without_newline(call: ast.Call) -> bool:
    if any(keyword.arg == "newline" for keyword in call.keywords):
        return False
    match call.func:
        case ast.Attribute(attr="write_text"):
            return True
        case _:
            mode = _open_mode(call) or ""
            return (
                _is_builtin_open(call)
                and _BINARY_MODE_FLAG not in mode
                and not _WRITE_MODE_FLAGS.isdisjoint(mode)
            )


def _offenders(roots: tuple[str, ...], is_offending: Callable[[ast.Call], bool]) -> list[str]:
    return [
        f"{source.relative_to(REPO_ROOT)}:{node.lineno}"
        for root in roots
        for source in sorted((REPO_ROOT / root).rglob("*.py"))
        for node in ast.walk(parsed(source))
        if isinstance(node, ast.Call) and is_offending(node)
    ]


def test_text_io_always_names_its_encoding() -> None:
    assert _offenders(_ROOTS, _is_unencoded_text_io) == []


def test_every_text_write_names_its_newline() -> None:
    assert _offenders(_WRITING_ROOTS, _is_text_write_without_newline) == []
