"""The repository root and one parse per source file, for the source lints."""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

from tests.io_guard import REPO_ROOT

__all__ = ["REPO_ROOT", "parsed"]


@cache
def parsed(path: Path) -> ast.Module:
    """The syntax tree of `path`, parsed once per process however many lints read it."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
