"""Tests for NeurallsSettings derived paths."""

from __future__ import annotations

from neuralls.platform.config.settings import NeurallsSettings


def test_settings_derived_paths(neuralls_settings: NeurallsSettings) -> None:
    """Derived directories live under output_dir."""
    assert neuralls_settings.figures_dir == neuralls_settings.output_dir / "figures"
