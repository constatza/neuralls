"""What a training job read, cost and wrote: the fit record a ``train-*`` stage keeps.

Training provenance, not a stage cost: the record names the dataset, split and folds the job
read, the checkpoint it wrote (by md5) and the tracking run it logged to. The fit stage the
report charges is derived from it (`FitRecord.fit_cost`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Final

from neuralls.domain.solver.models.cost import FitFolds, Known
from neuralls.shared.digest import Digest
from neuralls.shared.errors import ReasonedError
from neuralls.shared.types import CostProvenance, DatasetId

ARCHIVED_CHECKPOINT_SUFFIX: Final = ".ckpt"
_MD5_PATTERN: Final = re.compile(r"[0-9a-f]{32}")


class InvalidFitRecordReason(StrEnum):
    """Why a fit record's fields do not make one."""

    NOT_TOML = "not_toml"
    """The file is not TOML."""
    MISSING_OR_MISTYPED_FIELD = "missing_or_mistyped_field"
    """A field is missing, unknown or of the wrong type."""
    NEGATIVE_OR_NON_FINITE_WALL_TIME = "negative_or_non_finite_wall_time"
    """The wall time is no finite non-negative duration."""
    UNKNOWN_FOLDS = "unknown_folds"
    """The folds name no `FitFolds`."""
    MALFORMED_DATA_DIGEST = "malformed_data_digest"
    """The data digest is not a digest."""
    MALFORMED_SPLIT_DIGEST = "malformed_split_digest"
    """The split digest is not a digest."""
    MALFORMED_CHECKPOINT_MD5 = "malformed_checkpoint_md5"
    """The checkpoint md5 is not 32 lowercase hex digits."""
    ARCHIVE_NAME_MISMATCH = "archive_name_mismatch"
    """The archived checkpoint's name is not the one its md5 gives."""
    NO_SINGLE_TRACKING = "no_single_tracking"
    """The record holds not exactly one of a tracking run and the untracked marker."""


class FitRecordFieldError(ReasonedError[InvalidFitRecordReason], ValueError):
    """A fit record field that breaks the record's invariant; ``reason`` names which."""


@dataclass(frozen=True, slots=True)
class CheckpointMd5:
    """The md5 of a checkpoint file's bytes, 32 lowercase hex digits.

    md5 because DVC records the same hash of the ``model.ckpt`` out in its lock, so a lock
    entry names the archived copy of the checkpoint it saw.

    Attributes:
        hex: The digest.

    Raises:
        FitRecordFieldError: ``hex`` is not 32 lowercase hex digits.
    """

    hex: str

    def __post_init__(self) -> None:
        """Reject anything but 32 lowercase hex digits."""
        if _MD5_PATTERN.fullmatch(self.hex) is None:
            raise FitRecordFieldError(
                InvalidFitRecordReason.MALFORMED_CHECKPOINT_MD5,
                f"checkpoint md5 {self.hex!r} is not 32 lowercase hex digits",
            )

    def archive_name(self) -> PurePosixPath:
        """``<md5>.ckpt``: the archived copy's place, relative to the archive root."""
        return PurePosixPath(f"{self.hex}{ARCHIVED_CHECKPOINT_SUFFIX}")


@dataclass(frozen=True, slots=True)
class TrackedRun:
    """The tracking run a training job logged to live, for viewing only.

    Attributes:
        uri: The tracking store's URI.
        run_id: The run's id in that store.
    """

    uri: str
    run_id: str


@dataclass(frozen=True, slots=True)
class Untracked:
    """A training job that logged to no tracking run."""


type FitTracking = TrackedRun | Untracked


@dataclass(frozen=True, slots=True)
class FitRecord:
    """What fitting one trained model read and cost, written beside its checkpoint by training.

    Compare builds the model's method from it and the report charges its offline cost from
    it, so neither reads a tracking store.

    Attributes:
        wall_time_s: Wall time of the training job, in seconds.
        dataset: The dataset the job trained on.
        folds: The folds of the dataset's pinned split the job read.
        data_digest: Digest of the dataset's arrays, as its manifest recorded it when the job
            read them, so a reader can tell a regenerated dataset from the one the model was
            fit on.
        split_digest: Content digest of the pinned split file the job read, so a reader can
            tell a regenerated split from the one the model was fit on.
        extra_feature_names: Dataset arrays the network takes besides the residual.
        checkpoint: The md5 of the checkpoint the job wrote, which also names its archived
            copy (`CheckpointMd5.archive_name`).
        tracking: The tracking run the job logged to, if any.

    Raises:
        FitRecordFieldError: ``wall_time_s`` is negative or not finite.
    """

    wall_time_s: float
    dataset: DatasetId
    folds: FitFolds
    data_digest: Digest
    split_digest: Digest
    extra_feature_names: tuple[str, ...]
    checkpoint: CheckpointMd5
    tracking: FitTracking

    def __post_init__(self) -> None:
        """Reject a negative or non-finite wall time."""
        if not math.isfinite(self.wall_time_s) or self.wall_time_s < 0.0:
            raise FitRecordFieldError(
                InvalidFitRecordReason.NEGATIVE_OR_NON_FINITE_WALL_TIME,
                f"a fit wall time is a finite non-negative number, got {self.wall_time_s}",
            )

    def fit_cost(self) -> Known:
        """The fit stage this record charges: its wall time, from a past run."""
        return Known(self.wall_time_s, None, CostProvenance.HISTORICAL)
