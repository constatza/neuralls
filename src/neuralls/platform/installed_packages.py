"""What the running interpreter has installed: a distribution's version and its VCS commit."""

from __future__ import annotations

import json
from importlib import metadata
from typing import Final

DIRECT_URL_FILE: Final = "direct_url.json"
"""Distribution metadata file recording the VCS commit a package was installed from."""


def installed_version(distribution: str) -> str | None:
    """The installed version of ``distribution``; None when it is not installed."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def installed_commit(distribution: str) -> str | None:
    """The git commit ``distribution`` was installed from.

    None when it is not installed, or was installed from no VCS (a registry wheel, a local
    path), or its ``direct_url.json`` is unreadable or names no commit.
    """
    try:
        files = metadata.distribution(distribution).files or ()
        record = next((file for file in files if file.name == DIRECT_URL_FILE), None)
        if record is None:
            return None
        commit = json.loads(record.read_text(encoding="utf-8"))["vcs_info"]["commit_id"]
    except metadata.PackageNotFoundError, OSError, ValueError, KeyError, TypeError:
        return None
    return commit if isinstance(commit, str) and commit else None
