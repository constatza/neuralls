"""Read the order of file steps from the running code, and replay the unsafe overlaps on it.

check.py runs this file with pytest from the root of the checkout under test. It drives the
real `finalize_prepared_training` and the real `run_comparison_batch` on the fixtures of the
repository's own tests, watches their file operations with a Python audit hook, and writes the
steps to the JSON file named by VERIFY_STEPS_OUT. Only loading and building the network is
stood in for: the stand-in reads the file it is handed, as dlkit does.

An operation on a watched file that has no step in TrainedModels.tla fails the extraction. That
is deliberate: give the new operation a step and an effect in the spec before trusting a pass.
"""

# Fixtures are imported by name and then taken as arguments: to ruff, unused and redefined.
# ruff: noqa: F401, F811

from __future__ import annotations

import hashlib
import json
import os
import sys
import tomllib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from tests.integration.test_compare_trained_model import (
    archive,
    case_path,
    checkout,
    trained_checkpoint,
)
from tests.io.composition.test_training_checkpoint_files import (
    _finalize,
    files,
    finalization_workspace,
    prepared,
)

from neuralls.composition.assignments.comparison_batch import run_comparison_batch
from neuralls.composition.comparison import comparison_run
from neuralls.composition.comparison.trained_methods import StaleFitRecordError
from neuralls.composition.preconditioners import checkpoint_store
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    parse_preconditioner_config,
)
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    TrainedModelFiles,
    TrainedModels,
    checkpoint_md5,
    read_fit_record,
    write_checkpoint,
    write_fit_record,
)
from neuralls.shared.types import AssignmentId

STEPS_OUT = "VERIFY_STEPS_OUT"
STAGING = ".partial"
type Token = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Interrupt:
    """What another run does just before the first of ``points``: (operation, its count) pairs.

    Several points are alternatives: which one exists depends on the file the code reads.
    """

    points: frozenset[tuple[Token, int]]
    act: Callable[[], object]


@dataclass
class Watch:
    """The operations seen on the watched files, in order, and the interrupt still to happen."""

    kind_of: Callable[[Path], str | None]
    tokens: list[Token] = field(default_factory=list)
    interrupt: Interrupt | None = None

    def see(self, token: Token) -> None:
        seen = sum(earlier == token for earlier in self.tokens) + 1
        self.tokens.append(token)
        interrupt = self.interrupt
        if interrupt is not None and (token, seen) in interrupt.points:
            self.interrupt = None
            with unwatched():
                interrupt.act()


_active: list[Watch | None] = [None]


def _audit(event: str, args: tuple[object, ...]) -> None:
    watch = _active[0]
    if watch is None or event not in {"open", "os.remove", "os.rename", "os.truncate"}:
        return
    paths = [Path(os.fsdecode(a)) for a in args[:2] if isinstance(a, str | bytes | os.PathLike)]
    if event == "open":
        if not paths:
            return
        flags = args[2]
        writes = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR))
        kinds = [watch.kind_of(paths[0])]
        verb = "write" if writes else "read"
    else:
        kinds = [watch.kind_of(p) for p in paths]
        verb = event.removeprefix("os.")
    if any(kinds):
        watch.see((verb, *(kind or "elsewhere" for kind in kinds)))


sys.addaudithook(_audit)


@contextmanager
def watching(watch: Watch) -> Generator[Watch]:
    """Watch the block. An interrupt that never came would prove nothing, so it fails."""
    outer, _active[0] = _active[0], watch
    try:
        yield watch
    finally:
        _active[0] = outer
    if watch.interrupt is not None:
        pytest.fail(f"the replay never happened: no {sorted(watch.interrupt.points)} was seen")


@contextmanager
def unwatched() -> Generator[None]:
    outer, _active[0] = _active[0], None
    try:
        yield
    finally:
        _active[0] = outer


def _record_outcome(name: str, value: object) -> None:
    out = Path(os.environ[STEPS_OUT])
    known = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    out.write_text(json.dumps(known | {name: value}), encoding="utf-8")


# --- training -----------------------------------------------------------------------------


def _training_kinds(
    files: TrainedModelFiles,
    archive: CheckpointArchive,
    source_dir: Path,
) -> Callable[[Path], str | None]:
    def kind_of(path: Path) -> str | None:
        if path == files.checkpoint:
            return "checkpoint"
        if path == files.fit_record:
            return "record"
        if path.parent == files.checkpoint.parent:
            return "checkpoint-staging"
        if path.parent == files.fit_record.parent:
            return "record-staging"
        if path.is_relative_to(archive.root):
            return "archived" if path.suffix == ".ckpt" else "archive-staging"
        return "source" if path.parent == source_dir else None

    return kind_of


def _train_steps(tokens: list[Token], *, write_once: bool) -> list[str]:
    """The spec's steps for the operations ``tokens`` of one training's finalization."""
    source_name = {"checkpoint": "Checkpoint", "source": "Source"}
    copies = {
        "checkpoint": ("OpenCheckpoint", "FillCheckpoint"),
        "archive-staging": ("OpenArchivePartial", "FillArchivePartialFrom"),
        "archived": ("OpenArchiveInPlace", "FillArchiveInPlaceFrom"),
    }
    steps: list[str] = []
    looked_up = False
    rest = list(tokens)
    while rest:
        match rest:
            case [("read", str(origin)), ("write", str(target)), *tail] if (
                origin in source_name and target in copies
            ):
                opened, filled = copies[target]
                if target != "checkpoint":
                    if write_once and not looked_up:
                        steps.append("LookUpArchive")
                        looked_up = True
                    filled += source_name[origin]
                elif origin != "source":
                    pytest.fail("model.ckpt is written from a file the spec does not know")
                steps += [opened, filled]
            case [("read", "source"), ("write", "checkpoint-staging"), *tail]:
                pass
            case [("rename", "checkpoint-staging", "checkpoint"), *tail]:
                steps.append("FillCheckpoint")
            case [("read", str(origin)), *tail] if origin in source_name:
                steps.append(f"Hash{source_name[origin]}")
            case [("rename", "archive-staging", "archived"), *tail]:
                steps.append("RenameArchive")
            case [("remove", "record"), *tail]:
                steps.append("RemoveRecord")
            case [("write", "record-staging"), *tail]:
                pass
            case [("rename", "record-staging", "record"), *tail]:
                steps.append("WriteRecord")
            case [unknown, *_]:
                pytest.fail(f"training does {unknown}, which TrainedModels.tla has no step for")
        rest = tail
    return steps


@pytest.fixture
def source(prepared) -> Path:
    """The checkpoint the finished job left in its own workspace."""
    path = prepared.workspace.checkpoint_dir / "epoch.ckpt"
    path.write_bytes(b"weights of main")
    return path


def test_extract_training_steps(prepared, files, archive, source) -> None:
    kinds = _training_kinds(files, archive, source.parent)
    files.fit_record.parent.mkdir(parents=True)
    files.fit_record.write_text("old record", encoding="utf-8")
    with watching(Watch(kinds)) as first:
        record = _finalize(prepared, files, archive)
    with watching(Watch(kinds)) as again:
        _finalize(prepared, files, archive)

    touched_again = any("archive" in kind for token in again.tokens for kind in token[1:])
    _record_outcome("train", _train_steps(first.tokens, write_once=not touched_again))
    # A run-specific staging name would show here as a name other than <md5>.ckpt.partial.
    names: list[str] = []

    def named(path: Path) -> str | None:
        if path.parent == archive.root:
            names.append(path.name)
        return None

    archive.path(record.checkpoint).unlink()
    with watching(Watch(named)):
        _finalize(prepared, files, archive)
    shared = archive.path(record.checkpoint).name + STAGING
    _record_outcome("shared_partial_name", shared in names)


@pytest.fixture
def other_checkout(prepared, files, tmp_path):
    """Finish, for real, a training of the same assignment started in another worktree."""
    workspace = replace(prepared.workspace, root_dir=tmp_path / "other-ws")
    workspace.checkpoint_dir.mkdir(parents=True)
    (workspace.checkpoint_dir / "epoch.ckpt").write_bytes(b"weights of worktree")
    theirs = replace(prepared, workspace=workspace)
    their_files = replace(files, fit_record=tmp_path / "worktree" / "fits" / "net.toml")
    return lambda archive: _finalize(theirs, their_files, archive)


def _md5(content: bytes) -> str:
    return hashlib.md5(content).hexdigest()


def test_replay_record_names_the_other_checkouts_training(
    prepared,
    files,
    archive,
    source,
    other_checkout,
) -> None:
    """Main copies its model; worktree trains; main hashes model.ckpt and records that md5."""
    # The read that hashes: of model.ckpt, or of the job's own file, read once before to copy it.
    hashing = frozenset({(("read", "checkpoint"), 1), (("read", "source"), 2)})
    watch = Watch(
        _training_kinds(files, archive, source.parent),
        interrupt=Interrupt(hashing, lambda: other_checkout(archive)),
    )
    with watching(watch):
        _finalize(prepared, files, archive)
    named = read_fit_record(files.fit_record).checkpoint.hex
    _record_outcome("replay:RecordNamesItsOwnTraining", named != _md5(source.read_bytes()))


def test_replay_archive_holds_other_bytes_than_its_name(
    prepared,
    files,
    archive,
    source,
    other_checkout,
) -> None:
    """Main hashes model.ckpt; worktree trains; main archives model.ckpt under the old md5."""
    archiving = frozenset({(("read", "checkpoint"), 2), (("read", "source"), 3)})
    watch = Watch(
        _training_kinds(files, archive, source.parent),
        interrupt=Interrupt(archiving, lambda: other_checkout(archive)),
    )
    with watching(watch):
        _finalize(prepared, files, archive)
    named = read_fit_record(files.fit_record).checkpoint
    kept = archive.path(named).read_bytes()
    _record_outcome("replay:ArchiveHoldsWhatItsNameSays", _md5(kept) != named.hex)
    _record_outcome("replay:RecordedModelIsArchived", _md5(kept) != named.hex)


# --- comparing ----------------------------------------------------------------------------


@dataclass
class Compare:
    """One real compare of the trained method, and the bytes its network was loaded from."""

    run: Callable[[Watch], str]
    kinds: Callable[[Path], str | None]
    files: TrainedModelFiles
    archive: CheckpointArchive
    loaded: list[bytes]


@pytest.fixture
def compare(
    case_path,
    neuralls_settings,
    trained_checkpoint,
    checkout,
    tmp_path,
    monkeypatch,
    stub_input_gate,
) -> Compare:
    model_files = TrainedModels(case_path.key, neuralls_settings.output_dir, checkout).files(
        AssignmentId("net")
    )
    archive_root = tmp_path / "archive"
    monkeypatch.setenv("NEURALLS_ARCHIVE_DIR", str(archive_root))
    settings = neuralls_settings.model_copy(update={"archive_dir": archive_root})
    results = checkout / "results"
    loaded: list[bytes] = []

    def kinds(path: Path) -> str | None:
        if path == model_files.checkpoint:
            return "checkpoint"
        if path == model_files.fit_record:
            return "record"
        if path.is_relative_to(archive_root):
            return "archived"
        return "result" if path.is_relative_to(results) else None

    class Network:
        def cleanup(self) -> None: ...

    def create_predictor(_adapter: object, path: Path, *_a: object, **_k: object) -> Network:
        watch = _active[0]
        if watch is not None:
            watch.see(("load", watch.kind_of(Path(path)) or "elsewhere"))
        with unwatched():
            loaded.append(Path(path).read_bytes())
        return Network()

    monkeypatch.setattr(checkpoint_store.DLKitAdapter, "create_predictor", create_predictor)
    build = comparison_run._build_scheduled
    identity = parse_preconditioner_config({"type": "identity"})
    monkeypatch.setattr(
        comparison_run,
        "_build_scheduled",
        lambda service, matrix, config: build(
            service, matrix, identity if isinstance(config, NeuralPreconditionerConfig) else config
        ),
    )

    def run(watch: Watch) -> str:
        """The md5 the finished result records for its model."""
        loaded.clear()
        with watching(watch):
            (compared,) = run_comparison_batch(case_path, settings)
        with (compared.directory / "method_config.toml").open("rb") as stored:
            return tomllib.load(stored)["trained_models"]["net"]

    return Compare(run, kinds, model_files, CheckpointArchive(archive_root), loaded)


def _retrain(
    files: TrainedModelFiles,
    archive: CheckpointArchive,
    *,
    with_record: bool,
) -> None:
    """Another training's model.ckpt; with ``with_record``, this checkout's record of it too."""
    new = files.checkpoint.with_name("new-job.ckpt")
    new.write_bytes(b"another training")
    write_checkpoint(new, files.checkpoint)
    if with_record:
        old = read_fit_record(files.fit_record)
        archive.keep(files.checkpoint, checkpoint_md5(files.checkpoint))
        write_fit_record(
            files.fit_record, replace(old, checkpoint=checkpoint_md5(files.checkpoint))
        )


def _refused_when_replaced_before(compare: Compare, kind: str, path: Path, read: int) -> bool:
    """Whether the ``read``-th read of the ``kind`` file ``path`` refuses other bytes in it."""
    original = path.read_bytes()
    this_read = frozenset({(("read", kind), read)})
    watch = Watch(
        compare.kinds, interrupt=Interrupt(this_read, lambda: path.write_bytes(b"other bytes"))
    )
    try:
        compare.run(watch)
    except StaleFitRecordError:
        return True
    finally:
        path.write_bytes(original)
    return False


def test_extract_compare_steps(compare: Compare) -> None:
    archived = compare.archive.path(checkpoint_md5(compare.files.checkpoint))
    checked = {
        "checkpoint": ("CheckCheckpoint", compare.files.checkpoint),
        "archived": ("CheckArchived", archived),
    }
    watch = Watch(compare.kinds)
    compare.run(watch)
    steps: list[str] = []
    reads = dict.fromkeys(checked, 0)
    for token in watch.tokens:
        match token:
            case ("read", "record"):
                steps.append("ReadRecord")
            case ("read", str(kind)) if kind in checked:
                reads[kind] += 1
                step, path = checked[kind]
                if _refused_when_replaced_before(compare, kind, path, reads[kind]):
                    steps.append(step)
            case ("load", "checkpoint"):
                steps.append("LoadCheckpoint")
            case ("load", "archived"):
                steps.append("LoadArchived")
            case (_, "result", *_):
                if "WriteResult" not in steps:
                    steps.append("WriteResult")
            case unknown:
                pytest.fail(f"compare does {unknown}, which TrainedModels.tla has no step for")
    _record_outcome("compare", steps)


def test_compare_records_the_md5_of_the_record_it_read_last(compare: Compare) -> None:
    """The spec's ReadRecord replaces ``named``: a whole retrain before the last read is seen."""
    watch = Watch(compare.kinds)
    compare.run(watch)
    reads = watch.tokens.count(("read", "record"))
    last_read = frozenset({(("read", "record"), reads)})
    watch = Watch(
        compare.kinds,
        interrupt=Interrupt(
            last_read, lambda: _retrain(compare.files, compare.archive, with_record=True)
        ),
    )
    named = compare.run(watch)
    assert (named, compare.loaded) == (_md5(b"another training"), [b"another training"])


def test_replay_result_names_a_model_it_did_not_run(compare: Compare) -> None:
    """Compare checks model.ckpt; another checkout trains; compare loads the new model.ckpt."""
    loading = frozenset({(("load", "checkpoint"), 1), (("load", "archived"), 1)})
    watch = Watch(
        compare.kinds,
        interrupt=Interrupt(
            loading, lambda: _retrain(compare.files, compare.archive, with_record=False)
        ),
    )
    named = compare.run(watch)
    (ran,) = compare.loaded
    _record_outcome("replay:ResultNamesTheModelItRan", named != _md5(ran))
