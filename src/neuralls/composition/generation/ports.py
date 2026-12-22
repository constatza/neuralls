"""Contracts that generation and job materialization consume; adapters live in ``platform``."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from dlkit.infrastructure.types.split import IndexSplit

from neuralls.platform.storage.generation_timing import GenerationTiming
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


class GenerationTimingReader(Protocol):
    """Where each dataset's generation timing is read from, keyed by the dataset's id."""

    def read(self, dataset: DatasetId) -> GenerationTiming:
        """The wall time and peak memory of the generation that wrote ``dataset``.

        `UnrecordedGeneration` when the dataset was adopted without one.

        Raises:
            MissingGenerationTimingError: When no timing file exists for ``dataset``.
            InvalidGenerationTimingError: When a kept timing is malformed.
        """
        ...


class GenerationTimingStore(GenerationTimingReader, Protocol):
    """Where each dataset's generation timing lives, keyed by the dataset's id."""

    def write(self, dataset: DatasetId, usage: ResourceUsage) -> Path:
        """Keep ``usage`` for ``dataset``, replacing any earlier one; return the timing file."""
        ...

    def discard(self, dataset: DatasetId) -> None:
        """Remove the kept timing of ``dataset``, if any."""
        ...
