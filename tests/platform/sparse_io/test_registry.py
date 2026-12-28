"""The sparse backend registry returns the reader of each registered format."""

from __future__ import annotations

import pytest

from neuralls.platform.sparse_io.hdf5_store import Hdf5SparseReader
from neuralls.platform.sparse_io.registry import reader_for
from neuralls.platform.sparse_io.zarr_store import ZarrSparseReader


def test_reader_for_unregistered_format_raises() -> None:
    with pytest.raises(ValueError):
        reader_for("npy")


@pytest.mark.parametrize(
    ("format_name", "reader_type"),
    [("zarr", ZarrSparseReader), ("hdf5", Hdf5SparseReader)],
)
def test_reader_for_returns_the_reader_of_the_format(format_name: str, reader_type: type) -> None:
    assert type(reader_for(format_name)) is reader_type
