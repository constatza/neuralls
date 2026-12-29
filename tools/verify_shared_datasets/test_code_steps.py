"""Read the order of file and lock steps of one build and one run from the running code.

check.py runs this file with pytest from the root of the checkout under test. It drives the
real `generate_dataset` and the real `run_compare_unit` on the fixtures of the
repository's own tests and writes the steps to the JSON file named by VERIFY_STEPS_OUT.

Python's audit hook sees every file Python opens and every `flock`. What it cannot see is watched
where it is called: `h5py.File`, because the HDF5 library opens files itself, and `_file_digest`,
because a file read for its digest is noted or compared, not used.

An operation on a watched file that has no step in SharedDatasets.tla fails the extraction. That
is deliberate: give the new operation a step and an effect in the spec before trusting a pass.
"""

# Fixtures are imported by name and then taken as arguments: to ruff, unused and redefined.
# ruff: noqa: F401, F811

from __future__ import annotations

import fcntl
import json
import os
import sys
import tomllib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import pytest
import tomli_w
from tests.case_run_support import compare_case, generate_from_file
from tests.fakes.generation_timings import InMemoryGenerationTimingStore
from tests.integration.test_dataset_rebuilt_during_run import (
    SharedDataset,
    cases,
    dataset,
    settings,
)
from tests.integration.test_fit_on_held_out_members import (
    PodCase,
    build_dataset,
    pod_case,
)

from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dataset_hold import BUILD_LOCK_FILENAME, DatasetChangedError
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.manifest import DatasetGenerationIncompleteError
from neuralls.platform.storage.manifest_io import read_dataset_manifest
from neuralls.platform.storage.matrix_members import MATRIX_MEMBERS_FILENAME
from neuralls.shared import digest
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME

STEPS_OUT = "VERIFY_STEPS_OUT"
LATER_NS = 1_000_000_000
type Token = tuple[str, str]
"""What was done, and to which of the watched files."""

_NAMES = {
    BUILD_LOCK_FILENAME: "build-lock",
    HDF5_FILENAME: "data",
    DATASET_MANIFEST_FILENAME: "manifest",
    SPLIT_FILENAME: "split",
    MATRIX_MEMBERS_FILENAME: "members",
}


@dataclass
class Watch:
    """The operations seen on one dataset directory and one output directory, in order."""

    dataset: Path
    output: Path | None = None
    interrupt: tuple[int, Callable[[], None]] | None = None
    """What another process does just before the operation of this index."""
    tokens: list[Token] = field(default_factory=list)

    def kind_of(self, path: Path) -> str | None:
        if path.parent == self.dataset:
            return _NAMES.get(path.name, f"unknown file {path.name}")
        if self.output is not None and path.is_relative_to(self.output):
            return "output"
        return None

    def see(self, verb: str, path: Path) -> None:
        kind = self.kind_of(path)
        if kind is None:
            return
        self.name_the_manifest_written()
        if self.interrupt is not None and self.interrupt[0] == len(self.tokens):
            with unwatched():
                self.interrupt[1]()
        self.tokens.append((verb, kind))

    def name_the_manifest_written(self) -> None:
        """Tell the mark of an unfinished build from a finished one's manifest, once written."""
        if self.tokens and self.tokens[-1] == ("write", "manifest"):
            with unwatched():
                try:
                    read_dataset_manifest(self.dataset)
                    written = "final manifest"
                except DatasetGenerationIncompleteError:
                    written = "mark"
            self.tokens[-1] = ("write", written)


_active: list[Watch | None] = [None]


def _audit(event: str, args: tuple[object, ...]) -> None:
    watch = _active[0]
    if watch is None:
        return
    match event, args:
        case "open", (str() | bytes() | os.PathLike() as name, _, int(flags)):
            path = Path(os.fsdecode(name))
            if watch.kind_of(path) == "build-lock":
                return  # opening it does nothing; the flock does
            watch.see("write" if flags & (os.O_WRONLY | os.O_RDWR) else "read", path)
        case "fcntl.flock", (int(descriptor), int(operation)):
            path = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
            watch.see("unlock" if operation & fcntl.LOCK_UN else "lock", path)
        case (("os.remove" | "os.rename" | "os.truncate"), _):
            for name in args[:2]:
                if isinstance(name, str | bytes | os.PathLike):
                    watch.see(event.removeprefix("os."), Path(os.fsdecode(name)))


sys.addaudithook(_audit)


@contextmanager
def watching(watch: Watch) -> Generator[Watch]:
    _active[0] = watch
    try:
        yield watch
        watch.name_the_manifest_written()
    finally:
        _active[0] = None


@contextmanager
def unwatched() -> Generator[None]:
    outer, _active[0] = _active[0], None
    try:
        yield
    finally:
        _active[0] = outer


@pytest.fixture(autouse=True)
def seen_opens_and_digests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Show the watch each open and close of an HDF5 file, and each file digest."""

    class SeenFile(h5py.File):
        def __init__(self, name: str | Path, mode: str = "r", **options: object) -> None:
            super().__init__(name, mode, **options)
            if (watch := _active[0]) is not None:
                watch.see(f"open {mode}", Path(name))

        def close(self) -> None:
            if self.id and (watch := _active[0]) is not None:
                watch.see("close", Path(self.filename))
            super().close()

    file_digest = digest._file_digest

    def seen_digest(path: Path) -> digest.Digest:
        if (watch := _active[0]) is not None:
            watch.see("digest", path)
        with unwatched():
            return file_digest(path)

    monkeypatch.setattr(h5py, "File", SeenFile)
    monkeypatch.setattr(digest, "_file_digest", seen_digest)


def _record_outcome(name: str, value: object) -> None:
    out = Path(os.environ[STEPS_OUT])
    known = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    out.write_text(json.dumps(known | {name: value}), encoding="utf-8")


def _no_step_for(who: str, token: Token) -> str:
    return pytest.fail(f"{who} does {token}, which SharedDatasets.tla has no step for")


# --- building -----------------------------------------------------------------------------


def _build_steps(tokens: list[Token]) -> list[str]:
    """The spec's steps for the operations ``tokens`` of one build.

    Opening ``dataset.h5`` again while this process has it open takes no lock and empties
    nothing: the HDF5 library shares the file, so only the outermost open and close count.
    """
    steps: list[str] = []
    closes_as: list[str | None] = []
    for token in tokens:
        match token:
            case ("lock", "build-lock"):
                steps.append("TakeBuildLock")
            case ("unlock", "build-lock"):
                steps.append("ReleaseBuildLock")
            case ("read", "manifest"):
                pass  # the format guard: it can only refuse, and changes nothing
            case ("open r+" | "open a" | "open r", "data") if closes_as:
                closes_as.append(None)
            case ("open r+", "data") if "OpenData" not in steps:
                steps.append("ClaimData")
                closes_as.append("ReleaseClaim")
            case ("open w", "data") if not closes_as:
                steps.append("OpenData")
                closes_as.append("FillData")
            case ("open r", "data"):
                steps.append("ReadBindings")
                closes_as.append(None)
            case ("close", "data"):
                if (closing := closes_as.pop()) is not None:
                    steps.append(closing)
            case ("digest", "data"):
                steps.append("DigestData")
            case ("write", "mark"):
                steps += ["OpenMark", "FillMark"]
            case ("write", "split"):
                steps += ["OpenSplit", "FillSplit"]
            case ("digest", "split"):
                pass  # of the split this build has just written, for its members: changes nothing
            case ("write", "members"):
                steps += ["OpenMembers", "FillMembers"]
            case ("write", "final manifest"):
                steps += ["OpenManifest", "FillManifest"]
            case unknown:
                _no_step_for("a build", unknown)
    return steps


def test_extract_build_steps(dataset: SharedDataset, settings: NeurallsSettings) -> None:
    """The spec has one order of steps, so every matrix format must build in the same one."""
    orders: dict[str, list[str]] = {}
    for matrix_format in ("dense", "csr"):
        document = tomllib.loads(dataset.config.read_text(encoding="utf-8"))
        document["output"]["matrix_format"] = matrix_format
        dataset.config.write_text(tomli_w.dumps(document), encoding="utf-8")
        with watching(Watch(dataset.directory)) as watch:
            generate_from_file(dataset.config, settings, InMemoryGenerationTimingStore())
        orders[matrix_format] = _build_steps(watch.tokens)
    assert orders["csr"] == orders["dense"]
    _record_outcome("build", orders["dense"])


# --- running ------------------------------------------------------------------------------


def _run_steps(tokens: list[Token]) -> list[str]:
    """The spec's steps for the operations ``tokens`` of one run."""
    steps: list[str] = []
    closes_as: list[str | None] = []
    first_digest = {"manifest": "NoteManifest", "split": "NoteSplit"}
    for token, following in zip(tokens, [*tokens[1:], None], strict=True):
        match token:
            case ("open r", "data") if following == ("close", "data"):
                steps.append("ReadData")
                closes_as.append(None)
            case ("open r", "data") if not closes_as:
                steps.append("HoldData")
                closes_as.append("ReleaseData")
            case ("close", "data"):
                if (closing := closes_as.pop()) is not None:
                    steps.append(closing)
            case ("digest", "split") if steps[-1:] == ["ReadMembers"]:
                steps.append("CheckMembers")
            case ("digest", str(kind)) if kind in ("manifest", "split"):
                steps.append(first_digest.pop(kind, f"Check{kind.capitalize()}"))
            case ("read", "manifest"):
                steps.append("ReadManifest")
            case ("read", "split"):
                steps.append("ReadSplit")
            case ("read", "members"):
                steps.append("ReadMembers")
            case ("read", "output"):
                pass
            case (_, "output"):
                if "WriteOutput" not in steps:
                    steps.append("WriteOutput")
            case unknown:
                _no_step_for("a run", unknown)
    return steps


def test_extract_run_steps(pod_case: PodCase, neuralls_settings: NeurallsSettings) -> None:
    """A compare; then one whose dataset gets a rebuild of the same bytes before its last read.

    The method is fitted on another dataset than the watched one it solves on, so the compare
    also reads the members of both.
    """
    with watching(Watch(pod_case.evaluation, pod_case.result)) as watch:
        compare_case(pod_case.path, neuralls_settings)
    _record_outcome("run", _run_steps(watch.tokens))

    def rebuilt_the_same() -> None:
        manifest = pod_case.evaluation / DATASET_MANIFEST_FILENAME
        later = manifest.stat().st_mtime_ns + LATER_NS
        os.utime(manifest, ns=(later, later))

    last_read = max(i for i, token in enumerate(watch.tokens) if token == ("open r", "data"))
    refused = False
    try:
        with watching(Watch(pod_case.evaluation, pod_case.result, (last_read, rebuilt_the_same))):
            compare_case(pod_case.path, neuralls_settings)
    except DatasetChangedError:
        refused = True
    _record_outcome("checks_write_time", refused)


@pytest.fixture
def changed_seed() -> str:
    """Which seed the unused replacement of the ``dataset`` fixture changes."""
    return "data_seed"


@pytest.fixture
def held_out_matrices() -> tuple[int, ...]:
    """Seeds of matrices the dataset the POD basis is fitted on does not hold."""
    return (2, 3)
