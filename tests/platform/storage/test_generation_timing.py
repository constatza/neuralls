"""A dataset's generation timing round trips through the checkout's ``timings/`` workspace."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.storage.generation_timing import (
    FsGenerationTimingStore,
    InvalidGenerationTimingError,
    read_dataset_timing,
)
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId

DATASET = DatasetId("cg10-ani-64k")


@pytest.fixture
def store(tmp_path: Path) -> FsGenerationTimingStore:
    return FsGenerationTimingStore(CheckoutRoot(tmp_path))


def test_a_timing_round_trips_at_the_dataset_id_path(
    store: FsGenerationTimingStore, tmp_path: Path
) -> None:
    usage = ResourceUsage(wall_time_seconds=12.5, peak_memory_bytes=4096)

    assert store.read(DATASET) is None
    path = store.write(DATASET, usage)

    assert path == tmp_path / "timings" / "datasets" / "cg10-ani-64k.toml"
    assert sorted(path.parent.iterdir()) == [path]
    assert store.read(DATASET) == usage
    store.discard(DATASET)
    assert store.read(DATASET) is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("duration_seconds = \n", id="not-toml"),
        pytest.param("peak_memory_bytes = 1\n", id="no-duration"),
        pytest.param('duration_seconds = "slow"\npeak_memory_bytes = 1\n', id="string"),
        pytest.param("duration_seconds = true\npeak_memory_bytes = 1\n", id="bool-duration"),
        pytest.param("duration_seconds = -1.0\npeak_memory_bytes = 1\n", id="negative-duration"),
        pytest.param("duration_seconds = nan\npeak_memory_bytes = 1\n", id="nan-duration"),
        pytest.param("duration_seconds = inf\npeak_memory_bytes = 1\n", id="inf-duration"),
        pytest.param("duration_seconds = 1.0\npeak_memory_bytes = false\n", id="bool-peak"),
        pytest.param("duration_seconds = 1.0\npeak_memory_bytes = -1\n", id="negative-peak"),
        pytest.param("duration_seconds = 1.0\npeak_memory_bytes = 1.5\n", id="float-peak"),
    ],
)
def test_a_file_without_a_valid_timing_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "broken.toml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(InvalidGenerationTimingError) as error:
        read_dataset_timing(path)

    assert error.value.path == path
