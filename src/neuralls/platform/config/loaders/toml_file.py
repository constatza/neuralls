"""Read a TOML file as a raw mapping."""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

type RawConfigReader = Callable[[Path], Mapping[str, Any]]
"""Reads the raw TOML mapping of a config file; `load_raw_toml` at the disk edge."""


def load_raw_toml(path: Path) -> dict[str, Any]:
    """Load TOML file as raw dict without validation."""
    with open(path, "rb") as f:
        return tomllib.load(f)
