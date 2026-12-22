"""Write the member matrices of each given family config."""

from __future__ import annotations

from pathlib import Path

import typer

from neuralls.cli.batch import expand_case_configs, run_each
from neuralls.cli.error_messages import format_cli_error
from neuralls.cli.options import EnvFileOption, FamilyConfigsArgument, ProfileOption
from neuralls.composition.config import load_case_settings, load_family_config
from neuralls.composition.generation.family_generation import generate_family
from neuralls.shared.constants import EXIT_FAILURE


def generate_family_command(
    configs: FamilyConfigsArgument,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Write one matrix file per member seed of each family config, replacing existing files."""

    def run_one(config: Path) -> None:
        try:
            settings = load_case_settings(env_file, profile=profile)
            written = generate_family(load_family_config(config, settings))
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            typer.echo(format_cli_error("Error during family generation", exc), err=True)
            raise typer.Exit(code=EXIT_FAILURE) from exc

        for path in written:
            typer.echo(f"wrote {path}")

    run_each(expand_case_configs(configs), run_one)
