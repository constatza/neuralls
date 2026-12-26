"""Every text file is checked out with LF line endings, whatever the clone's ``core.autocrlf``.

DVC 3 hashes a dependency's raw bytes, so a clone that checks text out with CRLF (a Windows
machine with ``core.autocrlf = true``) gives every config, unit and source file another md5,
and every stage reruns. ``* text=auto eol=lf`` in ``.gitattributes`` pins LF for every file git
sees as text, so the bytes DVC hashes are the same on every machine.
"""

from __future__ import annotations

import subprocess

from tests.architecture_support import REPO_ROOT

PROBED_PATHS = (
    "pipeline/data/dvc.yaml",
    "pipeline/code/train.toml",
    "src/neuralls/__init__.py",
    "new.toml",
)
"""Tracked text files DVC hashes, plus a path that does not exist, so a new file is covered too."""

EXPECTED_ATTRIBUTES = ("text: auto", "eol: lf")


def _attributes(path: str) -> tuple[str, ...]:
    result = subprocess.run(
        ["git", "check-attr", "text", "eol", "--", path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return tuple(line.removeprefix(f"{path}: ") for line in result.stdout.splitlines())


def test_every_text_file_is_checked_out_with_lf() -> None:
    attributes = {path: _attributes(path) for path in PROBED_PATHS}
    assert attributes == dict.fromkeys(PROBED_PATHS, EXPECTED_ATTRIBUTES)
