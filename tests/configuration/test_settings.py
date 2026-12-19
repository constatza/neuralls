"""Tests for NeurallsSettings and explicit env-file loading."""

from __future__ import annotations

from neuralls.platform.config.settings import NeurallsSettings


def test_settings_derived_paths(neuralls_settings: NeurallsSettings) -> None:
    """Derived directories live under output_dir; the artifact location keeps native separators."""
    assert neuralls_settings.figures_dir == neuralls_settings.output_dir / "figures"
    assert neuralls_settings.mlruns_dir == neuralls_settings.output_dir / "mlruns"
    assert neuralls_settings.mlartifacts_dir == neuralls_settings.output_dir / "mlartifacts"
    # OS-native separators: as_posix() would turn a Windows UNC path into a double-slash form
    assert neuralls_settings.mlflow_artifact_location == str(neuralls_settings.mlartifacts_dir)


def test_settings_mlflow_uri_is_the_posix_sqlite_path_under_mlruns(
    neuralls_settings: NeurallsSettings,
) -> None:
    """The sqlite tracking URI uses forward slashes."""
    assert neuralls_settings.mlflow_tracking_uri == (
        f"sqlite:///{(neuralls_settings.mlruns_dir / 'mlflow.db').as_posix()}"
    )
