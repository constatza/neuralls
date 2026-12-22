"""In-memory ``GenerationTimingStore``: the same contract as ``FsGenerationTimingStore`` without a file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from neuralls.platform.storage.generation_timing import (
    GenerationTiming,
    MissingGenerationTimingError,
)
from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId


def _location(dataset: DatasetId) -> Path:
    return Path(f"{dataset}.toml")


@dataclass(slots=True)
class InMemoryGenerationTimingStore:
    timings: dict[DatasetId, GenerationTiming] = field(default_factory=dict)

    def read(self, dataset: DatasetId) -> GenerationTiming:
        if dataset not in self.timings:
            raise MissingGenerationTimingError(_location(dataset))
        return self.timings[dataset]

    def write(self, dataset: DatasetId, usage: ResourceUsage) -> Path:
        self.timings[dataset] = usage
        return _location(dataset)

    def discard(self, dataset: DatasetId) -> None:
        self.timings.pop(dataset, None)
