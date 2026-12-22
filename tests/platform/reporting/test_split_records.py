"""``splits.toml`` round trip and the separation claims a reader must not accept blindly."""

from __future__ import annotations

import tomllib

import pytest
import tomli_w

from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.platform.reporting.split_records import (
    decode_split_records,
    encode_split_records,
)


def test_records_survive_a_round_trip(split_records: tuple[DatasetSplitRecord, ...]) -> None:
    assert decode_split_records(encode_split_records(split_records)) == split_records


def test_a_disjoint_claim_over_overlapping_matrices_is_rejected(
    split_records: tuple[DatasetSplitRecord, ...],
) -> None:
    tables = tomllib.loads(encode_split_records(split_records).decode("utf-8"))
    tables["datasets"]["many"]["test_matrix_ids"] = [1]

    with pytest.raises(ValueError, match="both"):
        decode_split_records(tomli_w.dumps(tables).encode("utf-8"))


def test_a_payload_without_datasets_is_rejected() -> None:
    with pytest.raises(TypeError, match="datasets"):
        decode_split_records(b"")
