"""Tests for on-demand sweep expansion during case-config loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.config.loaders import load_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.sweep_expansion import ensure_generated_dataset_config


def test_missing_generated_dataset_is_created_on_load(
    sweep_case_config: Path, generated_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """A referenced `_generated/` file is expanded from its sweep and fills the dataset id."""
    cfg = load_case_config(sweep_case_config, neuralls_settings)

    assert generated_path.exists()
    assert cfg.datasets[0].id == "sweep-ds-10"


@pytest.mark.parametrize(
    ("force_expand", "expected_suffix"),
    [(False, "# edited\n"), (True, "")],
    ids=["kept-without-force", "recreated-with-force"],
)
def test_an_existing_generated_dataset_is_rewritten_only_with_force(
    sweep_case_config: Path,
    generated_path: Path,
    neuralls_settings: NeurallsSettings,
    force_expand: bool,
    expected_suffix: str,
) -> None:
    """An edited generated file survives a plain load; `force_expand` rewrites it from its sweep."""
    load_case_config(sweep_case_config, neuralls_settings)
    original = generated_path.read_text(encoding="utf-8")
    generated_path.write_text(original + "# edited\n", encoding="utf-8")

    load_case_config(sweep_case_config, neuralls_settings, force_expand=force_expand)

    assert generated_path.read_text(encoding="utf-8") == original + expected_suffix


def test_generated_path_without_sweep_source_is_left_missing(tmp_path: Path) -> None:
    """A `_generated/` path no sweep produces is not created; the caller's error stands."""
    missing = tmp_path / "datasets" / "_generated" / "nope.toml"
    (tmp_path / "datasets").mkdir()

    ensure_generated_dataset_config(missing)

    assert not missing.exists()


def test_path_outside_generated_dir_is_never_expanded(
    sweep_dataset_dir: Path,
) -> None:
    """Only `_generated/` paths trigger expansion."""
    typo = sweep_dataset_dir / "gaussian-cg-10.toml"

    ensure_generated_dataset_config(typo, force=True)

    assert not (sweep_dataset_dir / "_generated").exists()
