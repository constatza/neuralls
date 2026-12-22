"""The fit record a ``train-*`` stage writes and the archive it keeps checkpoints in."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import tomli_w

from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import (
    CheckpointMd5,
    FitRecord,
    FitTracking,
    InvalidFitRecordReason,
    TrackedRun,
    Untracked,
)
from neuralls.platform.storage.trained_model import (
    CheckpointArchive,
    InvalidFitRecordError,
    checkpoint_md5,
    encode_fit_record,
    read_fit_record,
    write_fit_record,
)
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import DatasetId

_MD5 = CheckpointMd5("0123456789abcdef0123456789abcdef")


def _record(tracking: FitTracking, extra_feature_names: tuple[str, ...] = ()) -> FitRecord:
    return FitRecord(
        wall_time_s=12.5,
        dataset=DatasetId("training"),
        folds=FitFolds.TRAIN_AND_VALIDATION,
        split_digest=parse_digest("sha256:" + "a" * 64),
        extra_feature_names=extra_feature_names,
        checkpoint=_MD5,
        tracking=tracking,
    )


@pytest.mark.parametrize(
    "record",
    [
        _record(TrackedRun("http://tracking.test:5000", "r1"), ("params",)),
        _record(Untracked()),
    ],
    ids=["tracked", "untracked"],
)
def test_a_fit_record_reads_back_as_written(tmp_path: Path, record: FitRecord) -> None:
    path = tmp_path / "fits" / "net.toml"

    write_fit_record(path, record)

    assert read_fit_record(path) == record


_VALID = encode_fit_record(_record(Untracked()))


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("wall_time_s = ", InvalidFitRecordReason.NOT_TOML),
        (
            tomli_w.dumps({key: value for key, value in _VALID.items() if key != "split_digest"}),
            InvalidFitRecordReason.MISSING_OR_MISTYPED_FIELD,
        ),
        (
            tomli_w.dumps({**_VALID, "wall_time_s": -1.0}),
            InvalidFitRecordReason.NEGATIVE_OR_NON_FINITE_WALL_TIME,
        ),
        (tomli_w.dumps({**_VALID, "folds": "test"}), InvalidFitRecordReason.UNKNOWN_FOLDS),
        (
            tomli_w.dumps({**_VALID, "split_digest": "sha256:short"}),
            InvalidFitRecordReason.MALFORMED_SPLIT_DIGEST,
        ),
        (
            tomli_w.dumps({**_VALID, "checkpoint": {"md5": "ABC", "archive": "ABC.ckpt"}}),
            InvalidFitRecordReason.MALFORMED_CHECKPOINT_MD5,
        ),
        (
            tomli_w.dumps({**_VALID, "checkpoint": {"md5": _MD5.hex, "archive": "other.ckpt"}}),
            InvalidFitRecordReason.ARCHIVE_NAME_MISMATCH,
        ),
        (
            tomli_w.dumps(
                {**_VALID, "tracking": {"uri": "http://tracking.test:5000", "run_id": "r1"}}
            ),
            InvalidFitRecordReason.NO_SINGLE_TRACKING,
        ),
        (
            tomli_w.dumps({**_VALID, "untracked": {"uri": "http://tracking.test:5000"}}),
            InvalidFitRecordReason.NO_SINGLE_TRACKING,
        ),
        (
            tomli_w.dumps(
                {
                    key: value
                    for key, value in {
                        **_VALID,
                        "tracking": {
                            "uri": "http://tracking.test:5000",
                            "run_id": "r1",
                            "experiment": "e1",
                        },
                    }.items()
                    if key != "untracked"
                }
            ),
            InvalidFitRecordReason.NO_SINGLE_TRACKING,
        ),
    ],
    ids=lambda value: value.value if isinstance(value, InvalidFitRecordReason) else "",
)
def test_a_malformed_fit_record_is_refused_naming_its_file_and_reason(
    tmp_path: Path, text: str, reason: InvalidFitRecordReason
) -> None:
    path = tmp_path / "net.toml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(InvalidFitRecordError) as invalid:
        read_fit_record(path)

    assert (invalid.value.path, invalid.value.reason) == (path, reason)


def test_an_archived_checkpoint_is_named_by_its_md5_and_never_overwritten(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.ckpt"
    first.write_bytes(b"weights")
    md5 = checkpoint_md5(first)
    archive = CheckpointArchive(tmp_path / "archive")

    archived = archive.keep(first, md5)
    archived.write_bytes(b"kept")
    again = archive.keep(first, md5)

    assert (md5.hex, archived, again, again.read_bytes(), sorted(archive.root.iterdir())) == (
        hashlib.md5(b"weights").hexdigest(),
        archive.root / f"{md5.hex}.ckpt",
        archived,
        b"kept",
        [archived],
    )
