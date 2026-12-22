"""In-memory ``GenerationTimingStore``: the same contract as ``FsGenerationTimingStore`` without a file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from neuralls.shared.device import ResourceUsage
from neuralls.shared.types import DatasetId


@dataclass(slots=True)
class InMemoryGenerationTimingStore:
    timings: dict[DatasetId, ResourceUsage] = field(default_factory=dict)

    def read(self, dataset: DatasetId) -> ResourceUsage | None:
        return self.timings.get(dataset)

    def write(self, dataset: DatasetId, usage: ResourceUsage) -> Path:
        self.timings[dataset] = usage
        return Path(f"{dataset}.toml")

    def discard(self, dataset: DatasetId) -> None:
        self.timings.pop(dataset, None)
