"""No ignore rule matches ``dvc.lock``.

DVC refuses every command while ``dvc.lock`` matches a git ignore rule, even when the lock is
force-tracked (``ERROR: '<repo>/dvc.lock' is git-ignored.``), so the run branch could not
``dvc repro``. Temporary repositories in the integration tests carry their own ``.gitignore``,
so only this check sees the checkout's.
"""

from __future__ import annotations

import subprocess

from tests.architecture_support import REPO_ROOT

NO_MATCH_EXIT_CODE = 1
"""``git check-ignore`` exit status when no ignore rule matches the path."""


def test_no_ignore_rule_matches_dvc_lock() -> None:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--verbose", "dvc.lock"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert (result.returncode, result.stdout) == (NO_MATCH_EXIT_CODE, "")
