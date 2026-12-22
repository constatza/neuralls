"""What generating one dataset cost, kept in the checkout's ``timings/`` workspace.

The timing is not in the dataset's ``manifest.json``: the comparison depends on the manifest, so
its bytes must be equal across two generations of one config, and a wall time never is. It lives
at ``<checkout>/timings/datasets/<dataset id>.toml``, keyed by the dataset's id
(`DataConfigFile.id`), so DVC caches and pushes it from the machine that generated the dataset
while the heavy data never leaves that machine.

A timing file holds either a measurement or, for a dataset ``neuralls pipeline adopt`` found
generated before timings were kept, the explicit `UnrecordedGeneration`: the dataset stage
declares the file as an out, so it exists for every dataset, and an unknown cost is never a zero.
"""

from __future__ import annotations

import json
import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, TypeIs, assert_never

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
_UNRECORDED_KEY: Final = "unrecorded"
_MANIFEST_DURATION_KEY: Final = "generation_duration_seconds"
_MANIFEST_PEAK_MEMORY_KEY: Final = "generation_peak_memory_bytes"
"""The fields a ``manifest.json`` written before timings moved to the checkout held them in."""


@dataclass(frozen=True, slots=True)
class UnrecordedGeneration:
    """A dataset whose generation kept no timing: its generation cost is unavailable.

    Attributes:
        reason: Why no timing exists, for whoever reads the file.
    """

    reason: str


type GenerationTiming = ResourceUsage | UnrecordedGeneration
"""What a timing file holds: the generation's measurement, or why there is none."""


class InvalidGenerationTimingError(ValueError):
    """A timing file exists but does not hold a timing.

    Attributes:
        path: The timing file.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Generation timing '{path}' is not a TOML table with a finite, non-negative "
            f"'{_DURATION_KEY}' and a non-negative integer '{_PEAK_MEMORY_KEY}', or with only "
            f"an '{_UNRECORDED_KEY}' reason. Run `{REGENERATE_DATASETS_COMMAND}` to rewrite it."
        )


class InvalidManifestTimingError(ValueError):
    """A dataset manifest holds a generation timing that is not one.

    Attributes:
        path: The manifest.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Dataset manifest '{path}' is not a JSON object whose '{_MANIFEST_DURATION_KEY}' "
            f"and '{_MANIFEST_PEAK_MEMORY_KEY}' are both absent (or null), or a finite, "
            f"non-negative duration and a non-negative integer byte count."
        )


def dataset_timing_location(dataset: DatasetId) -> PurePosixPath:
    """``timings/datasets/<dataset id>.toml``, relative to the checkout root."""
    return PurePosixPath(TIMINGS_DIRNAME, DATASET_TIMINGS_DIRNAME, f"{dataset}{TIMING_SUFFIX}")


def dataset_timing_path(checkout: CheckoutRoot, dataset: DatasetId) -> Path:
    """``<checkout>/timings/datasets/<dataset id>.toml``."""
    return checkout.path.joinpath(*dataset_timing_location(dataset).parts)


def write_dataset_timing(path: Path, timing: GenerationTiming) -> None:
    """Write ``timing`` to ``path``, creating its directory.

    The file is written beside ``path`` and renamed into place, so ``path`` either does not
    exist or holds a complete timing even after an interrupted run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    match timing:
        case ResourceUsage(wall_time_seconds=seconds, peak_memory_bytes=peak):
            payload: dict[str, str | int | float] = {_DURATION_KEY: seconds, _PEAK_MEMORY_KEY: peak}
        case UnrecordedGeneration(reason=reason):
            payload = {_UNRECORDED_KEY: reason}
        case unreachable:
            assert_never(unreachable)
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


def read_dataset_timing(path: Path) -> GenerationTiming:
    """The timing written to ``path``.

    Raises:
        FileNotFoundError: When ``path`` does not exist.
        InvalidGenerationTimingError: When it is not TOML, or holds neither a finite,
            non-negative duration and non-negative integer peak memory nor only a reason
            there is none.
    """
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise InvalidGenerationTimingError(path) from error
    if payload.keys() == {_UNRECORDED_KEY}:
        reason = payload[_UNRECORDED_KEY]
        if not isinstance(reason, str):
            raise InvalidGenerationTimingError(path)
        return UnrecordedGeneration(reason)
    seconds = payload.get(_DURATION_KEY)
    peak = payload.get(_PEAK_MEMORY_KEY)
    if not _is_duration(seconds) or not _is_byte_count(peak):
        raise InvalidGenerationTimingError(path)
    return ResourceUsage(float(seconds), peak)


def read_kept_timing(path: Path) -> ResourceUsage | None:
    """The measured timing kept at ``path``; ``None`` when there is none.

    A missing file logs one warning naming it; an `UnrecordedGeneration` file is the explicit
    record that none exists, so it is ``None`` without a warning.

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
    match read_dataset_timing(path):
        case ResourceUsage() as usage:
            return usage
        case UnrecordedGeneration():
            return None
        case unreachable:
            assert_never(unreachable)


def manifest_generation_timing(manifest: Path) -> GenerationTiming:
    """The generation timing a dataset's ``manifest.json`` holds, from its old timing fields.

    Before timings moved to the checkout, generation wrote its wall time and peak memory into
    the manifest; a manifest without them (or a current one) records `UnrecordedGeneration`.

    Raises:
        InvalidManifestTimingError: The manifest is not a JSON object, or holds only one of the
            two fields, or a value that is no duration or byte count.
    """
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InvalidManifestTimingError(manifest) from error
    if not isinstance(payload, dict):
        raise InvalidManifestTimingError(manifest)
    seconds = payload.get(_MANIFEST_DURATION_KEY)
    peak = payload.get(_MANIFEST_PEAK_MEMORY_KEY)
    if seconds is None and peak is None:
        return UnrecordedGeneration(f"'{manifest}' records no generation timing")
    if not _is_duration(seconds) or not _is_byte_count(peak):
        raise InvalidManifestTimingError(manifest)
    return ResourceUsage(float(seconds), peak)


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
