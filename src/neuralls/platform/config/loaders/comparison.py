"""Read and validate a comparison config."""

from __future__ import annotations

from pathlib import Path

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.toml_file import load_raw_toml
from neuralls.platform.config.models.comparison import ComparisonConfig, parse_comparison_config
from neuralls.platform.config.settings import NeurallsSettings


def load_comparison_config(path: Path, settings: NeurallsSettings) -> ComparisonConfig:
    """Load and validate a comparison TOML using context-aware path expansion."""
    raw = load_raw_toml(path)
    ctx = ConfigContext.for_file(path, settings)
    return parse_comparison_config(raw, context=ctx)
