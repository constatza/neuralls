"""What generating one dataset cost, kept in the checkout's ``timings/`` workspace.

The timing is not in the dataset's ``manifest.json``: the comparison depends on the manifest, so
its bytes must be equal across two generations of one config, and a wall time never is. It lives
at ``<checkout>/timings/datasets/<dataset id>.toml``, keyed by the dataset's id
(`DataConfigFile.id`), so DVC caches and pushes it from the machine that generated the dataset
while the heavy data never leaves that machine.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, TypeIs

import tomli_w
from loguru import logger

from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.shared.constants import REGENERATE_DATASETS_COMMAND
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId

TIMINGS_DIRNAME: Final = "timings"
DATASET_TIMINGS_DIRNAME: Final = "datasets"
TIMING_SUFFIX: Final = ".toml"
PARTIAL_SUFFIX: Final = ".partial"

_DURATION_KEY: Final = "duration_seconds"
_PEAK_MEMORY_KEY: Final = "peak_memory_bytes"


class InvalidGenerationTimingError(ValueError):
    """A timing file exists but does not hold a timing.

    Attributes:
        path: The timing file.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Generation timing '{path}' is not a TOML table with a finite, non-negative "
            f"'{_DURATION_KEY}' and a non-negative integer '{_PEAK_MEMORY_KEY}'. Run "
            f"`{REGENERATE_DATASETS_COMMAND}` to rewrite it."
        )


def dataset_timing_location(dataset: DatasetId) -> PurePosixPath:
    """``timings/datasets/<dataset id>.toml``, relative to the checkout root."""
    return PurePosixPath(TIMINGS_DIRNAME, DATASET_TIMINGS_DIRNAME, f"{dataset}{TIMING_SUFFIX}")


def dataset_timing_path(checkout: CheckoutRoot, dataset: DatasetId) -> Path:
    """``<checkout>/timings/datasets/<dataset id>.toml``."""
    return checkout.path.joinpath(*dataset_timing_location(dataset).parts)


def write_dataset_timing(path: Path, usage: ResourceUsage) -> None:
    """Write ``usage`` to ``path``, creating its directory.

    The file is written beside ``path`` and renamed into place, so ``path`` either does not
    exist or holds a complete timing even after an interrupted run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {_DURATION_KEY: usage.wall_time_seconds, _PEAK_MEMORY_KEY: usage.peak_memory_bytes}
    staging = path.with_name(path.name + PARTIAL_SUFFIX)
    staging.write_text(tomli_w.dumps(payload), encoding="utf-8")
    os.replace(staging, path)


def _is_duration(value: object) -> TypeIs[int | float]:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _is_byte_count(value: object) -> TypeIs[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def read_dataset_timing(path: Path) -> ResourceUsage:
    """The timing written to ``path``.

    Raises:
        FileNotFoundError: When ``path`` does not exist.
        InvalidGenerationTimingError: When it is not TOML, or holds no finite, non-negative
            duration and non-negative integer peak memory.
    """
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise InvalidGenerationTimingError(path) from error
    seconds = payload.get(_DURATION_KEY)
    peak = payload.get(_PEAK_MEMORY_KEY)
    if not _is_duration(seconds) or not _is_byte_count(peak):
        raise InvalidGenerationTimingError(path)
    return ResourceUsage(float(seconds), peak)


def read_kept_timing(path: Path) -> ResourceUsage | None:
    """The timing kept at ``path``; ``None``, with one warning naming the file, if none.

    Raises:
        InvalidGenerationTimingError: The kept timing is malformed.
    """
    if not path.exists():
        logger.warning(
            "No generation timing at '{}': its dataset's generation cost is unavailable. "
            "Run `{}` to record one.",
            path,
            REGENERATE_DATASETS_COMMAND,
        )
        return None
    return read_dataset_timing(path)


@dataclass(frozen=True, slots=True)
class FsGenerationTimingStore:
    """Keeps each dataset's timing at its `dataset_timing_path` in ``checkout``."""

    checkout: CheckoutRoot

    def read(self, dataset: DatasetId) -> ResourceUsage | None:
        """The kept timing of ``dataset``; ``None``, with one warning naming the file, if none."""
        return read_kept_timing(dataset_timing_path(self.checkout, dataset))

    def write(self, dataset: DatasetId, usage: ResourceUsage) -> Path:
        """Keep ``usage`` for ``dataset``, replacing any earlier timing; return the file."""
        path = dataset_timing_path(self.checkout, dataset)
        write_dataset_timing(path, usage)
        return path

    def discard(self, dataset: DatasetId) -> None:
        """Remove the kept timing of ``dataset``, if any."""
        dataset_timing_path(self.checkout, dataset).unlink(missing_ok=True)
