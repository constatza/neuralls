"""The load edge fills the context: symlinks below the config dir stay, `~` is the real home."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.platform.config.loaders import (
    load_case_config,
    load_comparison_config,
    load_data_config,
)
from neuralls.platform.config.models.dataset_source import DatasetFile, source_file
from neuralls.platform.config.settings import NeurallsSettings

DATA_CONFIG = """\
id = "anchored"

[source]
matrix_path = "{matrix_path}"

[generation]

[output]
"""


@pytest.fixture
def configs_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "configs"
    directory.mkdir()
    return directory


@pytest.fixture
def linked_dir(tmp_path: Path, configs_dir: Path) -> Path:
    """`configs/linked`, a symlink to a sibling of `configs`."""
    target = tmp_path / "real-target"
    target.mkdir()
    link = configs_dir / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlinks are not available: {error}")
    return link


@pytest.fixture
def home_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home directory both POSIX (`HOME`) and Windows (`USERPROFILE`) lookups find."""
    home = tmp_path / "fake-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


COMPARISON_CONFIG = """\
[general]

[general.params]
rtol = 1e-6

[general.data]
matrix_path = "~/matrix.npy"
rhs_path = "~/rhs.npy"

[[preconditioners]]
name = "jacobi"
type = "jacobi"
"""

type PathsReader = Callable[[Path, NeurallsSettings], tuple[Path | None, ...]]


def _data_matrix_path(config_path: Path, settings: NeurallsSettings) -> tuple[Path | None, ...]:
    return (Path(load_data_config(DatasetFile(config_path), settings).source.matrix_path),)


def _case_dataset_paths(config_path: Path, settings: NeurallsSettings) -> tuple[Path | None, ...]:
    return tuple(
        source_file(entry.source) for entry in load_case_config(config_path, settings).datasets
    )


def _comparison_data_paths(
    config_path: Path, settings: NeurallsSettings
) -> tuple[Path | None, ...]:
    data = load_comparison_config(config_path, settings).general.data
    return (data.matrix_path, data.rhs_path)


@pytest.mark.parametrize(
    ("file_name", "text", "read_paths", "expected_names"),
    [
        (
            "data.toml",
            DATA_CONFIG.format(matrix_path="linked/matrix.mtx"),
            _data_matrix_path,
            ("matrix.mtx",),
        ),
        (
            "case.toml",
            '[[datasets]]\npath = "linked/dataset.toml"\n',
            _case_dataset_paths,
            ("dataset.toml",),
        ),
    ],
    ids=["data-config", "case-config"],
)
def test_a_config_keeps_a_symlinked_directory(
    configs_dir: Path,
    linked_dir: Path,
    neuralls_settings: NeurallsSettings,
    file_name: str,
    text: str,
    read_paths: PathsReader,
    expected_names: tuple[str, ...],
) -> None:
    (linked_dir / "dataset.toml").write_text('id = "linked-dataset"\n', encoding="utf-8")
    config_path = configs_dir / file_name
    config_path.write_text(text, encoding="utf-8")

    assert read_paths(config_path, neuralls_settings) == tuple(
        linked_dir / name for name in expected_names
    )


@pytest.mark.parametrize(
    ("file_name", "text", "read_paths", "expected_names"),
    [
        (
            "data.toml",
            DATA_CONFIG.format(matrix_path="~/matrix.mtx"),
            _data_matrix_path,
            ("matrix.mtx",),
        ),
        (
            "case.toml",
            '[[datasets]]\npath = "~/dataset.toml"\n',
            _case_dataset_paths,
            ("dataset.toml",),
        ),
        ("comparison.toml", COMPARISON_CONFIG, _comparison_data_paths, ("matrix.npy", "rhs.npy")),
    ],
    ids=["data-config", "case-config", "comparison-config"],
)
def test_a_config_expands_tilde_from_the_real_home(
    configs_dir: Path,
    home_dir: Path,
    neuralls_settings: NeurallsSettings,
    file_name: str,
    text: str,
    read_paths: PathsReader,
    expected_names: tuple[str, ...],
) -> None:
    assert Path.home() == home_dir
    (home_dir / "dataset.toml").write_text('id = "home-dataset"\n', encoding="utf-8")
    config_path = configs_dir / file_name
    config_path.write_text(text, encoding="utf-8")

    assert read_paths(config_path, neuralls_settings) == tuple(
        home_dir / name for name in expected_names
    )
