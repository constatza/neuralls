"""A revision is dirty only after a code change; the lock commit names who holds dvc.lock."""

from __future__ import annotations

from neuralls.domain.pipeline.revision import (
    LockAt,
    LockCommit,
    LockModified,
    NoTrackedLock,
    checkout_revision_of,
    lock_commit_of,
)
from neuralls.shared.runtime_environment import (
    CleanRevision,
    DirtyRevision,
    decode_revision,
    encode_revision,
)

HEAD = "0fb17398" * 5
CLEAN = CleanRevision(HEAD)
DIRTY = DirtyRevision(HEAD)


def test_only_code_paths_mark_a_revision_dirty() -> None:
    porcelain = {
        "modified-source": [" M src/a.py"],
        "untracked-unit": ["?? pipeline/units/x.toml"],
        "stage-definitions": [" M dvc.yaml"],
        "renamed-into-code": ["R  notes.txt -> src/a.py"],
        "renamed-out-of-code": ["R  src/a.py -> notes.txt"],
        "quoted-path": ['?? "src/caf\\303\\251.py"'],
        "quoted-rename-outside": ['R  "a b.txt" -> "results/c d.txt"'],
        "lock": [" M dvc.lock"],
        "untracked-results": ["?? results/x/"],
        "clean": [],
    }
    dirty = {"modified-source", "untracked-unit", "stage-definitions", "renamed-into-code"}
    dirty |= {"renamed-out-of-code", "quoted-path"}

    assert {case: checkout_revision_of(HEAD, lines) for case, lines in porcelain.items()} == {
        case: DIRTY if case in dirty else CLEAN for case in porcelain
    }


def test_a_revision_round_trips_through_its_text() -> None:
    assert [decode_revision(encode_revision(r)) for r in (CLEAN, DIRTY)] == [CLEAN, DIRTY]


def test_the_lock_commit_is_head_only_when_it_holds_the_working_lock() -> None:
    cases: dict[str, tuple[list[str], list[str]]] = {
        "committed": (["dvc.lock"], []),
        "modified": (["dvc.lock"], [" M dvc.lock"]),
        "deleted": (["dvc.lock"], [" D dvc.lock"]),
        "staged-first-lock": (["dvc.lock"], ["A  dvc.lock"]),
        "untracked": ([], ["?? dvc.lock"]),
        "ignored-on-main": ([], []),
    }
    locks: dict[str, LockCommit] = {
        case: lock_commit_of(HEAD, tracked, status) for case, (tracked, status) in cases.items()
    }
    assert locks == {
        "committed": LockAt(HEAD),
        "modified": LockModified(),
        "deleted": LockModified(),
        "staged-first-lock": LockModified(),
        "untracked": NoTrackedLock(),
        "ignored-on-main": NoTrackedLock(),
    }
