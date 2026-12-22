"""In-memory ``GenerationTimingStore``: the same contract as ``FsGenerationTimingStore`` without a file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from neuralls.platform.storage.generation_timing import DatasetGenerationTiming


@dataclass(slots=True)
class InMemoryGenerationTimingStore:
    timings: dict[Path, DatasetGenerationTiming] = field(default_factory=dict)

    def read(self, dataset_dir: Path) -> DatasetGenerationTiming | None:
        return self.timings.get(dataset_dir)

    def write(self, dataset_dir: Path, timing: DatasetGenerationTiming) -> Path:
        self.timings[dataset_dir] = timing
        return dataset_dir.with_suffix(".toml")
