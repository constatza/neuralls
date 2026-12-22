"""Where a trained model's checkpoint and fit record lie, and the fit record's TOML codec.

A ``train-*`` stage writes both files and every reader takes them from here: the checkpoint
under the output data root, ``<output>/models/<case>/<config>/<assignment>/model.ckpt``,
since it is heavy and never leaves the machine that trained it; the fit record in the
checkout, ``fits/<case>/<config>/<assignment>.toml``, a small file DVC caches and pushes.
"""

from __future__ import annotations

import math
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

import tomli_w

from neuralls.domain.solver.models.cost import (
    FitFolds,
    FitRecord,
    FitTracking,
    TrackedRun,
    Untracked,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.shared.digest import MalformedDigestError, parse_digest
from neuralls.shared.types import AssignmentId, DatasetId

MODELS_DIRNAME: Final = "models"
CHECKPOINT_FILENAME: Final = "model.ckpt"
FITS_DIRNAME: Final = "fits"
FIT_RECORD_SUFFIX: Final = ".toml"

_WALL_TIME_KEY: Final = "wall_time_s"
_DATASET_KEY: Final = "dataset"
_FOLDS_KEY: Final = "folds"
_SPLIT_DIGEST_KEY: Final = "split_digest"
_EXTRA_FEATURES_KEY: Final = "extra_feature_names"
_TRACKING_KEY: Final = "tracking"
_UNTRACKED_KEY: Final = "untracked"
_URI_KEY: Final = "uri"
_RUN_ID_KEY: Final = "run_id"


def checkpoint_location(key: CaseConfigKey, assignment: AssignmentId) -> PurePosixPath:
    """``models/<case>/<config>/<assignment>/model.ckpt``, relative to the output data root."""
    return PurePosixPath(MODELS_DIRNAME, key.case, key.config, assignment, CHECKPOINT_FILENAME)


def fit_record_location(key: CaseConfigKey, assignment: AssignmentId) -> PurePosixPath:
    """``fits/<case>/<config>/<assignment>.toml``, relative to the checkout."""
    return PurePosixPath(FITS_DIRNAME, key.case, key.config, f"{assignment}{FIT_RECORD_SUFFIX}")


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


class InvalidFitRecordError(ValueError):
    """A fit record file that does not read as one.

    Attributes:
        path: The file.
        reason: What is wrong with it.
    """

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"Fit record '{path}' is invalid: {reason}.")
        self.path = path
        self.reason = reason


def encode_fit_record(record: FitRecord) -> dict[str, object]:
    """The TOML document of ``record``."""
    return {
        _WALL_TIME_KEY: record.wall_time_s,
        _DATASET_KEY: str(record.dataset),
        _FOLDS_KEY: record.folds.value,
        _SPLIT_DIGEST_KEY: str(record.split_digest),
        _EXTRA_FEATURES_KEY: list(record.extra_feature_names),
        **_encode_tracking(record.tracking),
    }


def _encode_tracking(tracking: FitTracking) -> dict[str, object]:
    match tracking:
        case TrackedRun(uri=uri, run_id=run_id):
            return {_TRACKING_KEY: {_URI_KEY: uri, _RUN_ID_KEY: run_id}}
        case Untracked():
            return {_UNTRACKED_KEY: {}}
        case unreachable:
            assert_never(unreachable)


def write_fit_record(path: Path, record: FitRecord) -> None:
    """Write ``record`` to ``path``, overwriting the file in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(encode_fit_record(record)), encoding="utf-8")


def read_fit_record(path: Path) -> FitRecord:
    """The fit record at ``path``.

    Raises:
        FileNotFoundError: No file is at ``path``.
        InvalidFitRecordError: The file is not a fit record.
    """
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise InvalidFitRecordError(path, f"not TOML ({error})") from error
    return decode_fit_record(path, document)


def decode_fit_record(path: Path, document: dict[str, object]) -> FitRecord:
    """The fit record ``document`` holds; ``path`` names it in errors.

    Raises:
        InvalidFitRecordError: A field is missing, unknown or malformed.
    """
    match document:
        case {
            "wall_time_s": float() | int() as wall_time,
            "dataset": str() as dataset,
            "folds": str() as folds,
            "split_digest": str() as split_digest,
            "extra_feature_names": list() as names,
            **tracking,
        } if not isinstance(wall_time, bool) and all(isinstance(n, str) for n in names):
            pass
        case _:
            raise InvalidFitRecordError(path, "a field is missing or has the wrong type")
    if not math.isfinite(wall_time) or wall_time < 0:
        raise InvalidFitRecordError(path, f"wall time {wall_time} is not a finite duration")
    try:
        fit_folds = FitFolds(folds)
        digest = parse_digest(split_digest)
    except (ValueError, MalformedDigestError) as error:
        raise InvalidFitRecordError(path, str(error)) from error
    return FitRecord(
        wall_time_s=float(wall_time),
        dataset=DatasetId(dataset),
        folds=fit_folds,
        split_digest=digest,
        extra_feature_names=tuple(str(name) for name in names),
        tracking=_decode_tracking(path, tracking),
    )


def _decode_tracking(path: Path, tracking: dict[str, object]) -> FitTracking:
    match tracking:
        case {"tracking": {"uri": str() as uri, "run_id": str() as run_id}} if len(tracking) == 1:
            return TrackedRun(uri, run_id)
        case {"untracked": {}} if len(tracking) == 1:
            return Untracked()
        case _:
            raise InvalidFitRecordError(
                path, f"expected exactly one of [{_TRACKING_KEY}] or [{_UNTRACKED_KEY}]"
            )
