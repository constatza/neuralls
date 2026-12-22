"""The fit record a ``train-*`` stage writes, read back as written or refused."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

from neuralls.domain.solver.models.cost import (
    FitFolds,
    FitRecord,
    FitTracking,
    TrackedRun,
    Untracked,
)
from neuralls.platform.storage.trained_model import (
    InvalidFitRecordError,
    encode_fit_record,
    read_fit_record,
    write_fit_record,
)
from neuralls.shared.digest import parse_digest
from neuralls.shared.types import DatasetId


def _record(tracking: FitTracking, extra_feature_names: tuple[str, ...] = ()) -> FitRecord:
    return FitRecord(
        wall_time_s=12.5,
        dataset=DatasetId("training"),
        folds=FitFolds.TRAIN_AND_VALIDATION,
        split_digest=parse_digest("sha256:" + "a" * 64),
        extra_feature_names=extra_feature_names,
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
    "document",
    [
        {key: value for key, value in _VALID.items() if key != "split_digest"},
        {**_VALID, "wall_time_s": -1.0},
        {**_VALID, "folds": "test"},
        {**_VALID, "tracking": {"uri": "http://tracking.test:5000", "run_id": "r1"}},
    ],
    ids=["missing-field", "negative-wall-time", "unknown-folds", "tracked-and-untracked"],
)
def test_a_malformed_fit_record_is_refused_naming_its_file(
    tmp_path: Path, document: dict[str, object]
) -> None:
    path = tmp_path / "net.toml"
    path.write_text(tomli_w.dumps(document), encoding="utf-8")

    with pytest.raises(InvalidFitRecordError) as invalid:
        read_fit_record(path)

    assert invalid.value.path == path
