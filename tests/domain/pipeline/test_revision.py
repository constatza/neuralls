"""A revision is dirty only after a code change; the lock commit names who holds dvc.lock."""

from __future__ import annotations

import pytest

from neuralls.domain.pipeline.revision import (
    LockAt,
    LockCommit,
    LockModified,
    NoTrackedLock,
    checkout_revision_of,
    lock_commit_of,
)
from neuralls.shared.runtime_environment import (
    CheckoutRevision,
    CleanRevision,
    DirtyRevision,
    decode_revision,
    encode_revision,
)

HEAD = "0fb17398" * 5
CLEAN = CleanRevision(HEAD)
DIRTY = DirtyRevision(HEAD)


@pytest.mark.parametrize(
    ("porcelain", "revision"),
    [
        pytest.param([" M src/a.py"], DIRTY, id="modified-source"),
        pytest.param(["?? pipeline/units/x.toml"], DIRTY, id="untracked-unit"),
        pytest.param([" M dvc.yaml"], DIRTY, id="stage-definitions"),
        pytest.param(["R  notes.txt -> src/a.py"], DIRTY, id="renamed-into-code"),
        pytest.param(["R  src/a.py -> notes.txt"], DIRTY, id="renamed-out-of-code"),
        pytest.param(['?? "src/caf\\303\\251.py"'], DIRTY, id="quoted-path"),
        pytest.param(['R  "a b.txt" -> "results/c d.txt"'], CLEAN, id="quoted-rename-outside"),
        pytest.param([" M dvc.lock"], CLEAN, id="lock"),
        pytest.param(["?? results/x/"], CLEAN, id="untracked-results"),
        pytest.param([], CLEAN, id="clean"),
    ],
)
def test_only_code_paths_mark_a_revision_dirty(
    porcelain: list[str], revision: CheckoutRevision
) -> None:
    assert checkout_revision_of(HEAD, porcelain) == revision


@pytest.mark.parametrize("revision", [CLEAN, DIRTY], ids=["clean", "dirty"])
def test_a_revision_round_trips_through_its_text(revision: CheckoutRevision) -> None:
    assert decode_revision(encode_revision(revision)) == revision


@pytest.mark.parametrize(
    ("tracked", "status", "lock"),
    [
        pytest.param(["dvc.lock"], [], LockAt(HEAD), id="committed"),
        pytest.param(["dvc.lock"], [" M dvc.lock"], LockModified(), id="modified"),
        pytest.param(["dvc.lock"], [" D dvc.lock"], LockModified(), id="deleted"),
        pytest.param(["dvc.lock"], ["A  dvc.lock"], LockModified(), id="staged-first-lock"),
        pytest.param([], ["?? dvc.lock"], NoTrackedLock(), id="untracked"),
        pytest.param([], [], NoTrackedLock(), id="ignored-on-main"),
    ],
)
def test_the_lock_commit_is_head_only_when_it_holds_the_working_lock(
    tracked: list[str], status: list[str], lock: LockCommit
) -> None:
    assert lock_commit_of(HEAD, tracked, status) == lock
