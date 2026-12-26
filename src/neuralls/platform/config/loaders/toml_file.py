"""Read a TOML file as a raw mapping."""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

type RawConfigReader = Callable[[Path], Mapping[str, Any]]
"""Reads the raw TOML mapping of a config file; `load_raw_toml` at the disk edge."""


class ConfigSyntaxError(ValueError):
    """A config file is no TOML.

    Attributes:
        path: The file.
    """

    def __init__(self, path: Path, detail: ValueError) -> None:
        self.path = path
        super().__init__(f"The config '{path}' is no TOML: {detail}")


def load_raw_toml(path: Path) -> dict[str, Any]:
    """Load TOML file as raw dict without validation.

    Raises:
        ConfigSyntaxError: The file is no TOML.
    """
    with open(path, "rb") as f:
        try:
            return tomllib.load(f)
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            raise ConfigSyntaxError(path, error) from error
