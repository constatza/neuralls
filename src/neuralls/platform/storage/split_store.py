"""Filesystem adapter for a dataset's pinned split file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from dlkit.infrastructure.io.index import load_split_indices
from dlkit.infrastructure.types.split import IndexSplit

from neuralls.platform.storage.text_files import write_share_text
from neuralls.shared.constants import REGENERATE_DATASETS_COMMAND, SPLIT_FILENAME
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason


@dataclass(frozen=True, slots=True)
class FsSplitStore:
    """Keeps the split as ``SPLIT_FILENAME`` inside the dataset directory."""

    def read(self, dataset_dir: Path) -> IndexSplit | None:
        split_path = dataset_dir / SPLIT_FILENAME
        return load_split_indices(split_path) if split_path.exists() else None

    def write(self, dataset_dir: Path, split: IndexSplit) -> Path:
        """Write ``split`` in place, in the JSON dlkit's split reader takes.

        Not through dlkit's writer, which renames a temporary file over the split: a
        data-root share refuses to rename over a file a past run opened.
        """
        split_path = dataset_dir / SPLIT_FILENAME
        write_share_text(split_path, json.dumps(split.model_dump(exclude_none=True)))
        return split_path

    def require(self, dataset_dir: Path) -> Path:
        split_path = dataset_dir / SPLIT_FILENAME
        if not split_path.exists():
            raise StageInputsStale(
                StageInputsStaleReason.SPLIT_MISSING,
                f"Dataset '{dataset_dir}' has no pinned split ({SPLIT_FILENAME}): "
                f"run `{REGENERATE_DATASETS_COMMAND}` first.",
            )
        return split_path
