"""Tests for NeurallsSettings derived paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.config.settings import NeurallsSettings


def test_settings_derived_paths(neuralls_settings: NeurallsSettings) -> None:
    """Derived directories live under output_dir."""
    assert neuralls_settings.figures_dir == neuralls_settings.output_dir / "figures"


@pytest.mark.parametrize("variable", ["NEURALLS_TRACKING_URI", "NEURALLS_TRACKING_STORE"])
def test_no_neuralls_variable_names_the_tracking_store(
    variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the profile names a store; ``MLFLOW_TRACKING_URI`` overrides it per session."""
    monkeypatch.setenv(variable, "http://env.test:5000")

    settings = NeurallsSettings.model_validate(
        {"processed_dir": Path("processed"), "output_dir": Path("output")}
    )

    assert settings.tracking_store is None
