"""``neuralls stage <unit>``: run one pipeline stage, the command every ``dvc.yaml`` stage runs."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from neuralls.cli.error_messages import format_cli_error
from neuralls.composition.config import load_case_settings
from neuralls.composition.pipeline.stage_runner import run_unit
from neuralls.shared.constants import EXIT_FAILURE


def stage(
    unit: Annotated[Path, typer.Argument(help="A unit file under pipeline/units/<kind>/.")],
) -> None:
    """Run the unit at UNIT in this process, by the kind its directory names.

    The profile's data roots must match pipeline/machine.yaml, whose thread count the stage
    runs with.
    """
    try:
        run = run_unit(unit, load_case_settings(None))
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(format_cli_error(f"Error running stage unit '{unit}'", exc), err=True)
        raise typer.Exit(code=EXIT_FAILURE) from exc
    typer.echo(run.machine.describe())
    for path in run.written:
        typer.echo(f"wrote {path}")
