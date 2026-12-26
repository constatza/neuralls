"""No ignore rule matches the ``dvc.lock`` DVC writes beside each rendered ``dvc.yaml``.

DVC refuses every command while a ``dvc.lock`` matches a git ignore rule, even when the lock is
force-tracked (``ERROR: '<repo>/pipeline/data/dvc.lock' is git-ignored.``), so the run branch
could not ``dvc repro``. Temporary repositories in the integration tests carry their own
``.gitignore``, so only this check sees the checkout's.
"""

from __future__ import annotations

import subprocess

from tests.architecture_support import REPO_ROOT

from neuralls.platform.config.pipeline_files import PIPELINE_DIR

NO_MATCH_EXIT_CODE = 1
"""``git check-ignore`` exit status when no ignore rule matches any path."""


def test_no_ignore_rule_matches_a_dvc_lock() -> None:
    dvc_files = sorted((REPO_ROOT / PIPELINE_DIR).rglob("dvc.yaml"))
    locks = [path.with_name("dvc.lock").relative_to(REPO_ROOT).as_posix() for path in dvc_files]
    assert locks
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--verbose", *locks],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert (result.returncode, result.stdout) == (NO_MATCH_EXIT_CODE, "")
