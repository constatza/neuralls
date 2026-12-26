"""A revision is dirty only after a code change; the lock commit names who holds dvc.lock."""

from __future__ import annotations

from pathlib import PurePosixPath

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
        "untracked-unit": ["?? pipeline/data/units/dataset/x.toml"],
        "stage-definitions": [" M pipeline/data/dvc.yaml"],
        "renamed-into-code": ["R  notes.txt -> src/a.py"],
        "renamed-out-of-code": ["R  src/a.py -> notes.txt"],
        "quoted-path": ['?? "src/caf\\303\\251.py"'],
        "quoted-rename-outside": ['R  "a b.txt" -> "results/c d.txt"'],
        "lock": [" M pipeline/data/dvc.lock"],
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


_EXPERIMENT_LOCK = "pipeline/experiments/a/b/dvc.lock"
_DATA_LOCK = "pipeline/data/dvc.lock"
_BOTH_LOCKS = [_DATA_LOCK, _EXPERIMENT_LOCK]


def test_the_lock_commit_is_head_only_when_it_holds_the_working_locks() -> None:
    cases: dict[str, tuple[list[str], list[str]]] = {
        "committed": (_BOTH_LOCKS, []),
        "experiment-modified": (_BOTH_LOCKS, [f" M {_EXPERIMENT_LOCK}"]),
        "data-modified": (_BOTH_LOCKS, [f" M {_DATA_LOCK}"]),
        "staged-first-lock": (_BOTH_LOCKS, [f"A  {_EXPERIMENT_LOCK}"]),
        "data-untracked": ([_EXPERIMENT_LOCK], [f"?? {_DATA_LOCK}"]),
        "only-data-committed": ([_DATA_LOCK], []),
        "none-on-main": ([], []),
    }
    locks: dict[str, LockCommit] = {
        case: lock_commit_of(HEAD, PurePosixPath(_EXPERIMENT_LOCK), tracked, status)
        for case, (tracked, status) in cases.items()
    }
    assert locks == {
        "committed": LockAt(HEAD),
        "experiment-modified": LockModified(),
        "data-modified": LockModified(),
        "staged-first-lock": LockModified(),
        "data-untracked": LockModified(),
        "only-data-committed": NoTrackedLock(),
        "none-on-main": NoTrackedLock(),
    }
