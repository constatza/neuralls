"""CaseConfigPath carries the absolute spelling that session tags and report lookups share."""

from __future__ import annotations

from pathlib import Path

from neuralls.platform.config.case_path import CaseConfigPath


def test_experiment_is_the_case_directory_and_the_config_stem_under_the_namespace() -> None:
    expected = {
        Path("configs/cases/spectral-3d-field/default.toml"): "neuralls/spectral-3d-field/default",
        Path("rhc/pod-sweep.toml"): "neuralls/rhc/pod-sweep",
    }

    assert {
        relative: CaseConfigPath.resolve(relative).key.experiment_name for relative in expected
    } == expected
