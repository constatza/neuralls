"""``neuralls pipeline``: render the DVC pipeline from the checkout's configs."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final

import typer

from neuralls.cli.error_messages import format_cli_error
from neuralls.composition.config import load_case_settings
from neuralls.composition.pipeline.adopt import Adoption, adopt_checkout, describe_adoption
from neuralls.composition.pipeline.checkout_render import (
    check_rendered_checkout,
    working_checkout_root,
    write_rendered_checkout,
)
from neuralls.composition.pipeline.machine import write_machine
from neuralls.composition.pipeline.workspace import WorkspaceDiff
from neuralls.shared.constants import EXIT_FAILURE

_DVC_COMMIT: Final = "dvc commit -f"

app = typer.Typer(
    help="Render the DVC pipeline, record this machine's roots and adopt its existing data.",
    no_args_is_help=True,
)

CheckOption = Annotated[
    bool,
    typer.Option(
        "--check",
        help="Write nothing; exit 1 when a rendered file differs from a fresh render.",
    ),
]

ThreadsOption = Annotated[
    int | None,
    typer.Option(
        "--threads",
        min=1,
        help="Threads every stage runs with; default: torch's default on this machine.",
    ),
]


def _echo_diff(diff: WorkspaceDiff) -> None:
    for label, paths in (("changed", diff.changed), ("added", diff.added), ("stale", diff.stale)):
        for path in paths:
            typer.echo(f"{label}: {path.render()}")


@app.command("render")
def render(check: CheckOption = False) -> None:
    """Write dvc.yaml, the stage units and the code and runtime deps from configs/."""
    working_dir = Path.cwd()
    try:
        diff = (
            check_rendered_checkout(working_dir) if check else write_rendered_checkout(working_dir)
        )
    except (OSError, ValueError) as exc:
        typer.echo(format_cli_error("Error rendering the pipeline", exc), err=True)
        raise typer.Exit(code=EXIT_FAILURE) from exc
    _echo_diff(diff)
    if check and not diff.is_clean:
        typer.echo(
            "The rendered pipeline is out of date: run `neuralls pipeline render`.", err=True
        )
        raise typer.Exit(code=EXIT_FAILURE)


@app.command("machine")
def machine(threads: ThreadsOption = None) -> None:
    """Write pipeline/machine.yaml: the active profile's data roots and this machine's facts."""
    try:
        path, written = write_machine(
            working_checkout_root(Path.cwd()), load_case_settings(None), threads
        )
    except (OSError, ValueError) as exc:
        typer.echo(format_cli_error("Error writing the machine vars", exc), err=True)
        raise typer.Exit(code=EXIT_FAILURE) from exc
    typer.echo(f"wrote {path} (threads {written.machine.threads})")


def _echo_adoption(adoption: Adoption) -> None:
    for stage in adoption.stages:
        typer.echo(describe_adoption(stage))
    targets = adoption.commit_targets()
    if not targets:
        typer.echo("No family or dataset stage has all its outs: nothing to commit.")
        return
    typer.echo("Record the adopted stages in dvc.lock without running them:")
    typer.echo(" ".join((_DVC_COMMIT, *(target.value for target in targets))))


@app.command("adopt")
def adopt() -> None:
    """Write the generation timings of existing datasets and print the stages to dvc-commit."""
    try:
        adoption = adopt_checkout(working_checkout_root(Path.cwd()), load_case_settings(None))
    except (OSError, ValueError) as exc:
        typer.echo(format_cli_error("Error adopting the existing data", exc), err=True)
        raise typer.Exit(code=EXIT_FAILURE) from exc
    _echo_adoption(adoption)
