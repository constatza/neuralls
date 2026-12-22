"""Tests for the profile-management CLI."""

from __future__ import annotations

import tomllib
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


def test_set_updates_an_existing_named_profile(
    tmp_path: Path, config_file: Path, profile_dirs: dict[str, Path]
) -> None:
    config_file.write_text(_profile_block("[profiles.laptop]", profile_dirs), encoding="utf-8")
    new_output = tmp_path / "new-output"

    result = runner.invoke(app, ["set", "output-dir", str(new_output), "laptop"])

    assert result.exit_code == 0
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert Path(config["profiles"]["laptop"]["output_dir"]).resolve() == new_output.resolve()


def test_a_failing_command_leaves_the_config_unchanged(
    config_file: Path, profile_dirs: dict[str, Path]
) -> None:
    """A missing profile, a file tracking URI and deleting the default profile all fail."""
    config_file.write_text(_profile_block("[default]", profile_dirs), encoding="utf-8")
    original_text = config_file.read_text(encoding="utf-8")
    commands = [
        ["set", "output-dir", "new-output", "laptop"],
        ["set", "tracking-uri", "file:///srv/mlruns"],
        ["delete", "default"],
        ["delete", "laptop"],
    ]

    exit_codes = [runner.invoke(app, args).exit_code for args in commands]

    assert [code != 0 for code in exit_codes] == [True] * len(commands)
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
