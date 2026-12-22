"""What generating one dataset cost, kept in the checkout's ``timings/`` workspace.

The timing is not in the dataset's ``manifest.json``: the comparison depends on the manifest, so
its bytes must be equal across two generations of one config, and a wall time never is. It lives
at ``<checkout>/timings/datasets/<dataset id>.toml``, keyed by the dataset's id
(`DataConfigFile.id`), so DVC caches and pushes it from the machine that generated the dataset
while the heavy data never leaves that machine.

A timing file holds the generation's measurement: the dataset stage declares it as an out and
every generation writes it, so it exists for every dataset.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, TypeIs

import tomli_w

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
_MEASURED_KEYS: Final = frozenset({_DURATION_KEY, _PEAK_MEMORY_KEY})


class InvalidGenerationTimingError(ValueError):
    """A timing file exists but does not hold a timing.

    Attributes:
        path: The timing file.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Generation timing '{path}' is not a UTF-8 TOML table holding exactly a finite, "
            f"non-negative '{_DURATION_KEY}' and a non-negative integer '{_PEAK_MEMORY_KEY}'. "
            f"Run `{REGENERATE_DATASETS_COMMAND}` to rewrite it."
        )


class MissingGenerationTimingError(FileNotFoundError):
    """A dataset's generation timing file does not exist.

    Every generation writes one, so a missing file is a dataset generated outside the
    pipeline, never an unknown cost to pass over.

    Attributes:
        path: The timing file.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"No generation timing at '{path}'. Run `{REGENERATE_DATASETS_COMMAND}` to generate "
            "the dataset."
        )


def dataset_timing_location(dataset: DatasetId) -> PurePosixPath:
    """``timings/datasets/<dataset id>.toml``, relative to the checkout root."""
    return PurePosixPath(TIMINGS_DIRNAME, DATASET_TIMINGS_DIRNAME, f"{dataset}{TIMING_SUFFIX}")


def dataset_timing_path(checkout: CheckoutRoot, dataset: DatasetId) -> Path:
    """``<checkout>/timings/datasets/<dataset id>.toml``."""
    return checkout.path.joinpath(*dataset_timing_location(dataset).parts)


def write_dataset_timing(path: Path, timing: ResourceUsage) -> None:
    """Write ``timing`` to ``path``, creating its directory.

    The file is written beside ``path`` and renamed into place, so ``path`` either does not
    exist or holds a complete timing even after an interrupted run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {_DURATION_KEY: timing.wall_time_seconds, _PEAK_MEMORY_KEY: timing.peak_memory_bytes}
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
    """The generation timing written to ``path``.

    Raises:
        MissingGenerationTimingError: When ``path`` does not exist.
        InvalidGenerationTimingError: When it is not UTF-8 TOML, or holds anything but exactly
            a finite, non-negative duration and a non-negative integer peak memory.
    """
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise MissingGenerationTimingError(path) from error
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise InvalidGenerationTimingError(path) from error
    keys = frozenset(payload)
    seconds = payload.get(_DURATION_KEY)
    peak = payload.get(_PEAK_MEMORY_KEY)
    if keys != _MEASURED_KEYS or not _is_duration(seconds) or not _is_byte_count(peak):
        raise InvalidGenerationTimingError(path)
    return ResourceUsage(float(seconds), peak)


@dataclass(frozen=True, slots=True)
class FsGenerationTimingStore:
    """Keeps each dataset's timing at its `dataset_timing_path` in ``checkout``."""

    checkout: CheckoutRoot

    def read(self, dataset: DatasetId) -> ResourceUsage:
        """The kept timing of ``dataset``.

        Raises:
            MissingGenerationTimingError: None is kept.
            InvalidGenerationTimingError: The kept timing is malformed.
        """
        return read_dataset_timing(dataset_timing_path(self.checkout, dataset))

    def write(self, dataset: DatasetId, usage: ResourceUsage) -> Path:
        """Keep ``usage`` for ``dataset``, replacing any earlier timing; return the file."""
        path = dataset_timing_path(self.checkout, dataset)
        write_dataset_timing(path, usage)
        return path

    def discard(self, dataset: DatasetId) -> None:
        """Remove the kept timing of ``dataset``, if any."""
        dataset_timing_path(self.checkout, dataset).unlink(missing_ok=True)
