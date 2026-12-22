"""A dataset's generation timing round trips through the checkout's ``timings/`` workspace."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.storage.generation_timing import (
    MANIFEST_WITHOUT_TIMING,
    FsGenerationTimingStore,
    InvalidGenerationTimingError,
    MissingGenerationTimingError,
    UnrecordedGeneration,
    read_dataset_timing,
    write_dataset_timing,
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

    path = store.write(DATASET, usage)

    assert path == tmp_path / "timings" / "datasets" / "cg10-ani-64k.toml"
    assert sorted(path.parent.iterdir()) == [path]
    assert store.read(DATASET) == usage
    store.discard(DATASET)
    with pytest.raises(MissingGenerationTimingError) as error:
        store.read(DATASET)
    assert error.value.path == path


def test_an_unrecorded_timing_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "unrecorded.toml"
    timing = UnrecordedGeneration(MANIFEST_WITHOUT_TIMING)

    write_dataset_timing(path, timing)

    assert read_dataset_timing(path) == timing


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
        pytest.param(
            'unrecorded = "lost"\nduration_seconds = 1.0\npeak_memory_bytes = 1\n',
            id="unrecorded-and-measured",
        ),
        pytest.param("duration_seconds = 1.0\npeak_memory_bytes = 1\nhost = 1\n", id="unknown-key"),
        pytest.param('unrecorded = ""\n', id="empty-reason"),
        pytest.param(b'unrecorded = "\xff"\n', id="not-utf-8"),
    ],
)
def test_a_file_without_a_valid_timing_is_refused(tmp_path: Path, text: str | bytes) -> None:
    path = tmp_path / "broken.toml"
    match text:
        case str():
            path.write_text(text, encoding="utf-8")
        case bytes():
            path.write_bytes(text)

    with pytest.raises(InvalidGenerationTimingError) as error:
        read_dataset_timing(path)

    assert error.value.path == path
