"""Rendering a checkout on disk applies the checks that need every config file it holds."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline.checkout_render import render_checkout
from neuralls.composition.pipeline.render import OrphanConfigError
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.context import SymbolicRoots
from tests.comparison_support import write_dataset_config


def test_a_dataset_config_no_case_names_is_refused(tmp_path: Path) -> None:
    datasets = tmp_path / "configs" / "datasets"
    datasets.mkdir(parents=True)
    write_dataset_config(datasets / "unused.toml", "unused")

    with pytest.raises(OrphanConfigError) as raised:
        render_checkout(SymbolicRoots.for_checkout(tmp_path))

    assert raised.value.paths == (RepoPath(PurePosixPath("configs/datasets/unused.toml")),)
