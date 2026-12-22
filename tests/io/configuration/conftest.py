"""Fixtures for config-loader tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import neuralls.platform.config.profile as profile_module
from neuralls.platform.config.context import ConfigContext, SymbolicRoots
from neuralls.platform.config.profile import PROFILE_ENV_VAR, ProfileConfig, save_profile
from neuralls.platform.config.settings import NeurallsSettings, RootVariable

_SWEEP_SPEC = """\
id = "sweep-ds"

[source]
matrix_path = "${NEURALLS_PROCESSED_DIR}/matrix.mtx"

[generation]
seed = 1

[[generation.strategy]]
name = "cg_errors"
samples = [10, 20]
stop = 5

[output]
data_dir = "${NEURALLS_PROCESSED_DIR}"
"""


@pytest.fixture(autouse=True)
def materialized_roots(runtime_root: Path, processed_root: Path, output_root: Path) -> None:
    """Create the roots and ``case.toml`` that the real loaders require to exist."""
    for directory in (runtime_root / "raw", processed_root, output_root):
        directory.mkdir(parents=True, exist_ok=True)
    (runtime_root / "case.toml").touch()


@pytest.fixture
def sweep_dataset_dir(tmp_path: Path) -> Path:
    """Directory holding one `gaussian-cg.sweep.toml` (samples 10 and 20)."""
    directory = tmp_path / "datasets"
    directory.mkdir()
    (directory / "gaussian-cg.sweep.toml").write_text(_SWEEP_SPEC, encoding="utf-8")
    return directory


@pytest.fixture
def nested_config_context(tmp_path: Path, neuralls_settings: NeurallsSettings) -> ConfigContext:
    """Context whose config_dir is ``tmp_path/configs``, a sibling of any ``tmp_path/elsewhere``."""
    return ConfigContext(
        config_path=tmp_path / "configs" / "config.toml",
        settings=neuralls_settings,
        home_dir=tmp_path / "home",
    )


_PLAIN_DATASET = """\
id = "plain"

[source]
matrix_path = "${NEURALLS_RAW_DIR}/matrix.mtx"

[generation]

[output]
"""


@pytest.fixture
def symbolic_repo(tmp_path: Path) -> Path:
    """A checkout holding `configs/datasets/plain.toml` and `gaussian-cg.sweep.toml`."""
    repo = tmp_path / "repo"
    datasets = repo / "configs" / "datasets"
    datasets.mkdir(parents=True)
    (repo / "configs" / "cases").mkdir()
    (datasets / "plain.toml").write_text(_PLAIN_DATASET, encoding="utf-8")
    (datasets / "gaussian-cg.sweep.toml").write_text(_SWEEP_SPEC, encoding="utf-8")
    return repo


@pytest.fixture
def write_symbolic_case(symbolic_repo: Path) -> Callable[[str], Path]:
    """Write the given text as `symbolic_repo`'s `configs/cases/case.toml`."""

    def write(text: str) -> Path:
        path = symbolic_repo / "configs" / "cases" / "case.toml"
        path.write_text(text, encoding="utf-8")
        return path

    return write


@pytest.fixture
def symbolic_roots(symbolic_repo: Path) -> SymbolicRoots:
    """Sentinel roots for `symbolic_repo`."""
    return SymbolicRoots.for_checkout(symbolic_repo)


@pytest.fixture
def machine_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine whose env, profile and home all name data roots a symbolic load must ignore."""
    machine = tmp_path / "machine"
    for variable in RootVariable:
        monkeypatch.setenv(variable.value, str(machine / "env" / variable.value))
    monkeypatch.setenv("HOME", str(machine / "home"))
    monkeypatch.setenv("USERPROFILE", str(machine / "home"))
    monkeypatch.delenv(PROFILE_ENV_VAR, raising=False)
    profile_file = machine / "user-config" / "config.toml"
    monkeypatch.setattr(profile_module, "USER_CONFIG_DIR", profile_file.parent)
    monkeypatch.setattr(profile_module, "USER_CONFIG_FILE", profile_file)
    save_profile(
        "default",
        ProfileConfig(
            raw_dir=machine / "profile" / "raw",
            processed_dir=machine / "profile" / "processed",
            output_dir=machine / "profile" / "output",
            archive_dir=machine / "profile" / "archive",
        ),
        _config_file=profile_file,
    )
