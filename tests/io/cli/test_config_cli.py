"""Tests for the profile-management CLI."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from functools import reduce
from operator import getitem
from pathlib import Path

import pytest
from typer.testing import CliRunner

import neuralls.cli.config as config_cli
import neuralls.platform.config.profile as profile_module
from neuralls.cli.config import app

runner = CliRunner()

_OLD_CONFIG = '[default]\nraw_dir = "/old"\n'


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the profile module and the CLI at a config file under ``tmp_path``."""
    path = tmp_path / "config.toml"
    monkeypatch.setattr(profile_module, "USER_CONFIG_DIR", path.parent)
    monkeypatch.setattr(profile_module, "USER_CONFIG_FILE", path)
    monkeypatch.setattr(config_cli, "USER_CONFIG_FILE", path)
    monkeypatch.delenv("NEURALLS_PROFILE", raising=False)
    return path


def _profile_block(header: str, dirs: dict[str, Path]) -> str:
    """One TOML profile table with the three root directories."""
    return "\n".join(
        [
            header,
            f'raw_dir = "{dirs["raw"].as_posix()}"',
            f'processed_dir = "{dirs["processed"].as_posix()}"',
            f'output_dir = "{dirs["output"].as_posix()}"',
        ]
    )


def _no_config(_path: Path) -> None:
    """Leave the config file absent."""


def _old_config(path: Path) -> None:
    """Write a stale config that ``init --force`` must replace."""
    path.write_text(_OLD_CONFIG, encoding="utf-8")


def test_create_writes_profile_when_all_root_flags_are_provided(
    tmp_path: Path, config_file: Path
) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    output = tmp_path / "output"

    result = runner.invoke(
        app,
        [
            "create",
            "laptop",
            "--raw-dir",
            str(raw),
            "--processed-dir",
            str(processed),
            "--output-dir",
            str(output),
        ],
    )

    assert result.exit_code == 0
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    laptop = config["profiles"]["laptop"]
    assert Path(laptop["raw_dir"]).resolve() == raw.resolve()
    assert Path(laptop["processed_dir"]).resolve() == processed.resolve()
    assert Path(laptop["output_dir"]).resolve() == output.resolve()


def test_create_fails_when_a_required_root_flag_is_missing(
    tmp_path: Path, config_file: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "create",
            "--raw-dir",
            str(tmp_path / "raw"),
            "--processed-dir",
            str(tmp_path / "processed"),
        ],
    )

    assert result.exit_code == 2
    assert not config_file.exists()


@pytest.mark.parametrize(
    ("prepare", "args"),
    [(_no_config, ["init"]), (_old_config, ["init", "--force"])],
    ids=["fresh", "force-overwrites"],
)
def test_init_writes_template_config(
    config_file: Path, prepare: Callable[[Path], None], args: list[str]
) -> None:
    prepare(config_file)

    result = runner.invoke(app, args)

    assert result.exit_code == 0
    assert config_file.read_text(encoding="utf-8") == config_cli._TEMPLATE


@pytest.mark.parametrize(
    ("header", "profile_args", "table_path"),
    [
        ("[default]", [], ("default",)),
        ("[profiles.laptop]", ["laptop"], ("profiles", "laptop")),
    ],
    ids=["default-profile", "named-profile"],
)
def test_set_updates_an_existing_profile(
    tmp_path: Path,
    config_file: Path,
    profile_dirs: dict[str, Path],
    header: str,
    profile_args: list[str],
    table_path: tuple[str, ...],
) -> None:
    config_file.write_text(_profile_block(header, profile_dirs), encoding="utf-8")
    new_output = tmp_path / "new-output"

    result = runner.invoke(app, ["set", "output-dir", str(new_output), *profile_args])

    assert result.exit_code == 0
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert Path(reduce(getitem, table_path, config)["output_dir"]).resolve() == (
        new_output.resolve()
    )


@pytest.mark.parametrize(
    "args",
    [
        ["set", "output-dir", "new-output", "laptop"],
        ["set", "tracking-uri", "file:///srv/mlruns"],
        ["delete", "default"],
        ["delete", "laptop"],
    ],
    ids=[
        "set-missing-profile",
        "set-file-tracking-uri",
        "delete-default-profile",
        "delete-missing-profile",
    ],
)
def test_a_failing_command_leaves_the_config_unchanged(
    config_file: Path, profile_dirs: dict[str, Path], args: list[str]
) -> None:
    config_file.write_text(_profile_block("[default]", profile_dirs), encoding="utf-8")
    original_text = config_file.read_text(encoding="utf-8")

    result = runner.invoke(app, args)

    assert result.exit_code != 0
    assert config_file.read_text(encoding="utf-8") == original_text


def test_show_resolves_the_tracking_uri_that_set_stored(
    config_file: Path, profile_dirs: dict[str, Path]
) -> None:
    config_file.write_text(_profile_block("[default]", profile_dirs), encoding="utf-8")
    uri = "http://tracking.test:5000"

    set_result = runner.invoke(app, ["set", "tracking-uri", uri])
    show_result = runner.invoke(app, ["show"])

    assert (set_result.exit_code, show_result.exit_code) == (0, 0)
    assert show_result.stdout.splitlines()[-2:] == [
        f"  tracking_uri:  {uri}",
        f"Tracking: {uri} (from profile)",
    ]


def test_delete_removes_existing_named_profile(
    tmp_path: Path, config_file: Path, profile_dirs: dict[str, Path]
) -> None:
    laptop_dirs = {k: tmp_path / "mnt" / k for k in ("raw", "processed", "output")}
    config_file.write_text(
        _profile_block("[default]", profile_dirs)
        + "\n\n"
        + _profile_block("[profiles.laptop]", laptop_dirs),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["delete", "laptop"])

    assert result.exit_code == 0
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == {
        "default": {
            "raw_dir": profile_dirs["raw"].as_posix(),
            "processed_dir": profile_dirs["processed"].as_posix(),
            "output_dir": profile_dirs["output"].as_posix(),
        }
    }
