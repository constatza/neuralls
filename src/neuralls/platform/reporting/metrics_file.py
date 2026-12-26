"""A report scope's ``metrics.toml``: one number per metric key, logged as its run's metrics."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import tomli_w

METRICS_FILE: Final = "metrics.toml"
"""A scope's metrics, one key per metric."""


def write_metrics_file(path: Path, metrics: Mapping[str, float]) -> None:
    """Write ``metrics`` to ``path``, sorted by key."""
    path.write_bytes(tomli_w.dumps(dict(sorted(metrics.items()))).encode("utf-8"))


def read_metrics_file(path: Path) -> dict[str, float]:
    """The metrics a scope's ``metrics.toml`` at ``path`` holds.

    Raises:
        TypeError: A value is not a number.
    """
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    if not all(
        isinstance(value, int | float) and not isinstance(value, bool) for value in payload.values()
    ):
        raise TypeError(f"every metric of {path} must be a number")
    return {key: float(value) for key, value in payload.items()}
