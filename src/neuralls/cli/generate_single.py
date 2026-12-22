"""Generate one dataset from one dataset config."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from neuralls.cli.error_messages import format_cli_error
from neuralls.cli.options import EnvFileOption, ProfileOption
from neuralls.composition.config import DatasetFile, load_case_settings
from neuralls.composition.generation.default_services import generation_timings_for
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.shared.constants import EXIT_FAILURE, SYMBOL_ERROR, SYMBOL_SUCCESS


def generate_single(
    config: Annotated[Path, typer.Argument(help="Path to a dataset config TOML.")],
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Generate or collect one dataset from one dataset config."""
    try:
        settings = load_case_settings(env_file, profile=profile)
        typer.echo(f"Loading data config: {config}")
        output_path = process_data_from_config(
            DatasetFile(config), settings, generation_timings_for(config)
        )

        typer.echo(f"\n{SYMBOL_SUCCESS} Data processing complete!")
        typer.echo(f"  Output: {output_path}")
        typer.echo("  Files:")
        for file in sorted(output_path.glob("*")):
            typer.echo(f"    - {file.name}")
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(
            f"\n{SYMBOL_ERROR} {format_cli_error('Error during data generation', exc)}", err=True
        )
        raise typer.Exit(code=EXIT_FAILURE) from exc
