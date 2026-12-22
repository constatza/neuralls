"""Contracts that generation and job materialization consume; adapters live in ``platform``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from dlkit.infrastructure.types.split import IndexSplit

from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId


class SplitStore(Protocol):
    """Where a dataset's pinned train/validation/test split lives."""

    def read(self, dataset_dir: Path) -> IndexSplit | None:
        """The pinned split of ``dataset_dir``, or ``None`` when none was pinned."""
        ...

    def write(self, dataset_dir: Path, split: IndexSplit) -> Path:
        """Pin ``split`` for ``dataset_dir``, replacing any earlier one; return the split file."""
        ...

    def require(self, dataset_dir: Path) -> Path:
        """The pinned split file of ``dataset_dir``.

        Raises:
            StageInputsStale: When generation has not pinned a split for the dataset.
        """
        ...


class GenerationTimingStore(Protocol):
    """Where each dataset's generation timing lives, keyed by the dataset's id."""

    def read(self, dataset: DatasetId) -> ResourceUsage | None:
        """The wall time and peak memory of the generation that wrote ``dataset``.

        ``None`` when none was kept.

        Raises:
            InvalidGenerationTimingError: When a kept timing is malformed.
        """
        ...

    def write(self, dataset: DatasetId, usage: ResourceUsage) -> Path:
        """Keep ``usage`` for ``dataset``, replacing any earlier one; return the timing file."""
        ...

    def discard(self, dataset: DatasetId) -> None:
        """Remove the kept timing of ``dataset``, if any."""
        ...


type GenerationTimings = Mapping[DatasetId, ResourceUsage]
"""Timings read from a `GenerationTimingStore` before a comparison runs; a dataset without a
kept timing has no entry."""
