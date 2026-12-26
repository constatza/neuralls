"""Where a trained model's checkpoint and fit record lie, its archive, and the record's codec.

A ``train-*`` stage writes both files and every reader takes them from here: the checkpoint
under the output data root, ``<output>/models/<case>/<config>/<assignment>/model.ckpt``,
since it is heavy and never leaves the machine that trained it; the fit record in the
checkout, ``fits/<case>/<config>/<assignment>.toml``, a small file DVC caches and pushes.
Training also keeps a write-once copy of each checkpoint in the archive root,
``<archive>/<md5>.ckpt``, which the record names by the md5 it carries.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tomllib
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

import tomli_w

from neuralls.domain.pipeline.operation import subject_segment
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import (
    CheckpointMd5,
    FitRecord,
    FitRecordFieldError,
    FitTracking,
    InvalidFitRecordReason,
    TrackedRun,
    Untracked,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.settings import NeurallsSettings, RootVariable
from neuralls.platform.storage.text_files import PARTIAL_SUFFIX, write_checkout_text
from neuralls.shared.digest import Digest, MalformedDigestError, parse_digest
from neuralls.shared.errors import ReasonedError
from neuralls.shared.types import AssignmentId, DatasetId

MODELS_DIRNAME: Final = "models"
CHECKPOINT_FILENAME: Final = "model.ckpt"
FITS_DIRNAME: Final = "fits"
FIT_RECORD_SUFFIX: Final = ".toml"


class _Key(StrEnum):
    """The fit record's TOML keys, shared by its encoder and decoder."""

    WALL_TIME = "wall_time_s"
    DATASET = "dataset"
    FOLDS = "folds"
    DATA_DIGEST = "data_digest"
    SPLIT_DIGEST = "split_digest"
    EXTRA_FEATURES = "extra_feature_names"
    CHECKPOINT = "checkpoint"
    MD5 = "md5"
    ARCHIVE = "archive"
    TRACKING = "tracking"
    UNTRACKED = "untracked"
    URI = "uri"
    RUN_ID = "run_id"


_TRACKED_RUN_KEYS: Final = frozenset({_Key.URI, _Key.RUN_ID})
"""The keys of ``[tracking]``, and no other."""
_MD5: Final = "md5"


def checkpoint_location(key: CaseConfigKey, assignment: AssignmentId) -> PurePosixPath:
    """``models/<case>/<config>/<assignment>/model.ckpt``, relative to the output data root."""
    return PurePosixPath(
        MODELS_DIRNAME, key.case, key.config, subject_segment(assignment), CHECKPOINT_FILENAME
    )


def fit_record_location(key: CaseConfigKey, assignment: AssignmentId) -> PurePosixPath:
    """``fits/<case>/<config>/<assignment>.toml``, relative to the checkout."""
    return PurePosixPath(
        FITS_DIRNAME, key.case, key.config, f"{subject_segment(assignment)}{FIT_RECORD_SUFFIX}"
    )


@dataclass(frozen=True, slots=True)
class TrainedModelFiles:
    """The two files one assignment's training writes.

    Attributes:
        checkpoint: The model checkpoint, under the output data root.
        fit_record: The fit record, in the checkout.
    """

    checkpoint: Path
    fit_record: Path


@dataclass(frozen=True, slots=True)
class TrainedModels:
    """Where the trained models of one case config lie on one machine.

    Attributes:
        key: The case config whose assignments trained them.
        output_dir: The output data root (a sentinel when loaded for a render).
        checkout: The checkout holding the fit records.
    """

    key: CaseConfigKey
    output_dir: Path
    checkout: Path

    def files(self, assignment: AssignmentId) -> TrainedModelFiles:
        """The checkpoint and fit record of ``assignment``."""
        return TrainedModelFiles(
            checkpoint=self.output_dir.joinpath(*checkpoint_location(self.key, assignment).parts),
            fit_record=self.checkout.joinpath(*fit_record_location(self.key, assignment).parts),
        )


def write_checkpoint(source: Path, destination: Path) -> None:
    """Copy the checkpoint at ``source`` to ``destination``, overwriting it in place.

    The destination is opened for writing, never removed or renamed: a DVC out kept on a
    shared drive may refuse both, while its bytes can still be replaced.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("wb") as writer:
        shutil.copyfileobj(reader, writer)


def checkpoint_md5(path: Path) -> CheckpointMd5:
    """The md5 of the checkpoint file at ``path``.

    Raises:
        FileNotFoundError: No file is at ``path``.
    """
    with path.open("rb") as reader:
        return CheckpointMd5(hashlib.file_digest(reader, _MD5).hexdigest())


@dataclass(frozen=True, slots=True)
class CheckpointArchive:
    """The machine's write-once checkpoint archive: each checkpoint kept as ``<md5>.ckpt``.

    A ``model.ckpt`` is overwritten by the next training of its assignment, in any checkout of
    the machine; its archived copy is never overwritten, so compare loads the model from here,
    and a result computed from an older model still finds the model its fit record names.

    Attributes:
        root: The archive data root (``NEURALLS_ARCHIVE_DIR``).
    """

    root: Path

    def path(self, md5: CheckpointMd5) -> Path:
        """Where the checkpoint of ``md5`` is archived."""
        return self.root.joinpath(*md5.archive_name().parts)

    def keep(self, source: Path, md5: CheckpointMd5) -> Path:
        """Archive the checkpoint at ``source``, whose md5 is ``md5``; return its archived path.

        Write-once: a copy already archived under ``md5`` holds the same bytes and is kept as
        it is. A new copy is written beside its final name and renamed onto it, so the final
        name only ever names a complete file. The staging name is this call's own: two
        trainings archiving equal checkpoints at once would otherwise empty each other's file.

        Raises:
            OSError: The copy could not be written.
        """
        archived = self.path(md5)
        if archived.exists():
            return archived
        partial = archived.with_name(f"{archived.name}.{uuid.uuid4().hex}{PARTIAL_SUFFIX}")
        write_checkpoint(source, partial)
        os.replace(partial, archived)
        return archived

    def holds(self, md5: CheckpointMd5) -> bool:
        """Whether the archive has a copy under ``md5`` whose bytes have that md5."""
        archived = self.path(md5)
        return archived.exists() and checkpoint_md5(archived) == md5


class ArchiveRootUnsetError(ValueError):
    """Training keeps every checkpoint in the archive root, which the settings leave unset."""

    def __init__(self) -> None:
        variable = RootVariable.ARCHIVE_DIR
        super().__init__(
            f"{variable.value} is not set: training keeps a copy of every checkpoint in the "
            "checkpoint archive; set it in the profile or the environment."
        )


def checkpoint_archive(settings: NeurallsSettings) -> CheckpointArchive:
    """The machine's checkpoint archive, under the archive root of ``settings``.

    Raises:
        ArchiveRootUnsetError: The archive root is unset.
    """
    match settings.archive_dir:
        case None:
            raise ArchiveRootUnsetError
        case Path() as root:
            return CheckpointArchive(root)


class InvalidFitRecordError(ReasonedError[InvalidFitRecordReason], ValueError):
    """A fit record file that does not read as one.

    Attributes:
        path: The file.
    """

    def __init__(self, path: Path, reason: InvalidFitRecordReason, detail: str) -> None:
        super().__init__(reason, f"Fit record '{path}' is invalid: {detail}.")
        self.path = path

    def _constructor_args(self) -> tuple[object, ...]:
        return (self.path, self.reason, self.detail)


def encode_fit_record(record: FitRecord) -> dict[str, object]:
    """The TOML document of ``record``."""
    return {
        _Key.WALL_TIME.value: record.wall_time_s,
        _Key.DATASET.value: str(record.dataset),
        _Key.FOLDS.value: record.folds.value,
        _Key.DATA_DIGEST.value: str(record.data_digest),
        _Key.SPLIT_DIGEST.value: str(record.split_digest),
        _Key.EXTRA_FEATURES.value: list(record.extra_feature_names),
        _Key.CHECKPOINT.value: {
            _Key.MD5.value: record.checkpoint.hex,
            _Key.ARCHIVE.value: record.checkpoint.archive_name().as_posix(),
        },
        **_encode_tracking(record.tracking),
    }


def _encode_tracking(tracking: FitTracking) -> dict[str, object]:
    match tracking:
        case TrackedRun(uri=uri, run_id=run_id):
            return {_Key.TRACKING.value: {_Key.URI.value: uri, _Key.RUN_ID.value: run_id}}
        case Untracked():
            return {_Key.UNTRACKED.value: {}}
        case unreachable:
            assert_never(unreachable)


def write_fit_record(path: Path, record: FitRecord) -> None:
    """Write ``record`` to ``path`` atomically: a checkout out (`write_checkout_text`)."""
    write_checkout_text(path, tomli_w.dumps(encode_fit_record(record)))


def remove_fit_record(path: Path) -> None:
    """Remove the fit record at ``path``, if there is one.

    Training removes an assignment's record before it overwrites the checkpoint, so a
    training stopped halfway leaves a checkpoint with no record, never a record naming
    another checkpoint.
    """
    path.unlink(missing_ok=True)


def read_fit_record(path: Path) -> FitRecord:
    """The fit record at ``path``.

    Raises:
        FileNotFoundError: No file is at ``path``.
        InvalidFitRecordError: The file is not a fit record.
    """
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise InvalidFitRecordError(path, InvalidFitRecordReason.NOT_TOML, str(error)) from error
    return decode_fit_record(path, document)


def decode_fit_record(path: Path, document: dict[str, object]) -> FitRecord:
    """The fit record ``document`` holds; ``path`` names it in errors.

    Raises:
        InvalidFitRecordError: A field is missing, unknown or malformed; its ``reason`` says
            which.
    """
    match document:
        case {
            _Key.WALL_TIME: float() | int() as wall_time,
            _Key.DATASET: str() as dataset,
            _Key.FOLDS: str() as folds,
            _Key.DATA_DIGEST: str() as data_digest,
            _Key.SPLIT_DIGEST: str() as split_digest,
            _Key.EXTRA_FEATURES: list() as names,
            _Key.CHECKPOINT: {_Key.MD5: str() as md5, _Key.ARCHIVE: str() as archive} as stored,
            **tracking,
        } if (
            not isinstance(wall_time, bool)
            and set(stored) == {_Key.MD5, _Key.ARCHIVE}
            and all(isinstance(name, str) for name in names)
        ):
            pass
        case _:
            raise InvalidFitRecordError(
                path,
                InvalidFitRecordReason.MISSING_OR_MISTYPED_FIELD,
                "a field is missing, unknown or has the wrong type",
            )
    try:
        fit_folds = FitFolds(folds)
    except ValueError as error:
        raise InvalidFitRecordError(
            path, InvalidFitRecordReason.UNKNOWN_FOLDS, f"no folds are named {folds!r}"
        ) from error
    data = _decode_digest(path, data_digest, InvalidFitRecordReason.MALFORMED_DATA_DIGEST)
    split = _decode_digest(path, split_digest, InvalidFitRecordReason.MALFORMED_SPLIT_DIGEST)
    try:
        checkpoint = CheckpointMd5(md5)
        record = FitRecord(
            wall_time_s=float(wall_time),
            dataset=DatasetId(dataset),
            folds=fit_folds,
            data_digest=data,
            split_digest=split,
            extra_feature_names=tuple(str(name) for name in names),
            checkpoint=checkpoint,
            tracking=_decode_tracking(path, tracking),
        )
    except FitRecordFieldError as error:
        raise InvalidFitRecordError(path, error.reason, error.detail) from error
    if PurePosixPath(archive) != checkpoint.archive_name():
        raise InvalidFitRecordError(
            path,
            InvalidFitRecordReason.ARCHIVE_NAME_MISMATCH,
            f"archive {archive!r} is not {checkpoint.archive_name().as_posix()!r}",
        )
    return record


def _decode_digest(path: Path, text: str, malformed: InvalidFitRecordReason) -> Digest:
    try:
        return parse_digest(text)
    except MalformedDigestError as error:
        raise InvalidFitRecordError(path, malformed, str(error)) from error


def _decode_tracking(path: Path, tracking: dict[str, object]) -> FitTracking:
    match tracking:
        case {_Key.TRACKING: {_Key.URI: str() as uri, _Key.RUN_ID: str() as run_id} as tracked} if (
            len(tracking) == 1 and tracked.keys() == _TRACKED_RUN_KEYS
        ):
            return TrackedRun(uri, run_id)
        case {_Key.UNTRACKED: dict() as untracked} if len(tracking) == 1 and not untracked:
            return Untracked()
        case _:
            raise InvalidFitRecordError(
                path,
                InvalidFitRecordReason.NO_SINGLE_TRACKING,
                f"expected exactly one of [{_Key.TRACKING}] or [{_Key.UNTRACKED}]",
            )
