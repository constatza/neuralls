"""What generating one dataset cost, kept in the checkout's ``timings/`` workspace.

The timing is not in the dataset's ``manifest.json``: the comparison depends on the manifest, so
its bytes must be equal across two generations of one config, and a wall time never is.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import tomli_w

from neuralls.platform.config.checkout import CheckoutRoot

_DURATION_KEY: Final = "duration_seconds"
_PEAK_MEMORY_KEY: Final = "peak_memory_bytes"


@dataclass(frozen=True, slots=True)
class DatasetGenerationTiming:
    """Wall time and peak memory of the generation that wrote one dataset.

    Attributes:
        duration_seconds: Wall time of the whole build, every strategy and the storage writes.
        peak_memory_bytes: Process peak-RSS growth during the build, a lower bound
            (`shared/device.py::track_resource_usage`).
    """

    duration_seconds: float
    peak_memory_bytes: int


class InvalidGenerationTimingError(ValueError):
    """A timing file exists but does not hold a timing.

    Attributes:
        path: The timing file.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Generation timing '{path}' lacks a numeric '{_DURATION_KEY}' or "
            f"'{_PEAK_MEMORY_KEY}'. Regenerate the dataset to rewrite it."
        )


def write_dataset_timing(path: Path, timing: DatasetGenerationTiming) -> None:
    """Write ``timing`` to ``path``, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {_DURATION_KEY: timing.duration_seconds, _PEAK_MEMORY_KEY: timing.peak_memory_bytes}
    path.write_text(tomli_w.dumps(payload), encoding="utf-8")


def read_dataset_timing(path: Path) -> DatasetGenerationTiming:
    """The timing written to ``path``.

    Raises:
        FileNotFoundError: When ``path`` does not exist.
        InvalidGenerationTimingError: When it holds no timing.
    """
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    seconds = payload.get(_DURATION_KEY)
    peak = payload.get(_PEAK_MEMORY_KEY)
    if not isinstance(seconds, int | float) or not isinstance(peak, int):
        raise InvalidGenerationTimingError(path)
    return DatasetGenerationTiming(float(seconds), peak)


@dataclass(frozen=True, slots=True)
class FsGenerationTimingStore:
    """Keeps each dataset's timing at its `CheckoutRoot.dataset_timing_path`."""

    checkout: CheckoutRoot

    def read(self, dataset_dir: Path) -> DatasetGenerationTiming | None:
        path = self.checkout.dataset_timing_path(dataset_dir)
        return read_dataset_timing(path) if path.exists() else None

    def write(self, dataset_dir: Path, timing: DatasetGenerationTiming) -> Path:
        path = self.checkout.dataset_timing_path(dataset_dir)
        write_dataset_timing(path, timing)
        return path
