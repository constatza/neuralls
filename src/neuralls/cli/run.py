"""``neuralls run <address>``: check the rendered pipeline, then let ``dvc repro`` run it."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from neuralls.cli.error_messages import format_cli_error
from neuralls.composition.pipeline.pipeline_run import ReproFlag, pipeline_stages, repro
from neuralls.composition.pipeline.run_targets import known_addresses, run_targets
from neuralls.shared.constants import EXIT_FAILURE

AddressArgument = Annotated[
    str | None,
    typer.Argument(
        metavar="ADDRESS",
        help="<case>/<config>, `data` (the shared family and dataset stages) or `all`, "
        "optionally with :<stage glob>.",
        show_default=False,
    ),
]
ListOption = Annotated[
    bool,
    typer.Option("--list", help="Run nothing; print every address, or the stages ADDRESS selects."),
]
DryOption = Annotated[
    bool, typer.Option("--dry", help="Run nothing; print the stages DVC would run.")
]
ForceOption = Annotated[
    bool,
    typer.Option(
        "--force",
        "-f",
        help="Run the selected stages even where DVC calls them up to date. On a whole "
        "experiment without -s this also retrains its models and regenerates the datasets it "
        "shares with others, which takes hours: narrow it with a stage glob and -s.",
    ),
]
SingleOption = Annotated[
    bool,
    typer.Option(
        "--single-item", "-s", help="Run only the selected stages, not the stages they need."
    ),
]
KeepGoingOption = Annotated[
    bool,
    typer.Option(
        "--keep-going", "-k", help="After a stage fails, still run those that do not need it."
    ),
]


def _print_list(address: str | None) -> None:
    files = pipeline_stages(Path.cwd())
    lines = (
        known_addresses(files)
        if address is None
        else (line for target in run_targets(address, files) for line in target.stage_addresses())
    )
    for line in lines:
        typer.echo(line)


def run(
    address: AddressArgument = None,
    list_addresses: ListOption = False,
    dry: DryOption = False,
    force: ForceOption = False,
    single_item: SingleOption = False,
    keep_going: KeepGoingOption = False,
) -> None:
    """Bring ADDRESS up to date with `dvc repro`, the stages it needs included.

    A rendered pipeline that is out of date is refused first. DVC decides what is stale and in
    which order it runs; the exit code is DVC's.

    Examples: `neuralls run ani-64k/default`, `neuralls run ani-64k/default --dry`,
    `neuralls run 'ani-64k/default:compare-*' -f -s` (time every method again), `neuralls run all`.
    """
    if address is None and not list_addresses:
        raise typer.BadParameter("name an address, or --list them.", param_hint="ADDRESS")
    try:
        if address is None or list_addresses:
            _print_list(address)
            return
        given = {
            ReproFlag.DRY: dry,
            ReproFlag.FORCE: force,
            ReproFlag.SINGLE_ITEM: single_item,
            ReproFlag.KEEP_GOING: keep_going,
        }
        exit_code = repro(address, tuple(flag for flag, on in given.items() if on), Path.cwd())
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(format_cli_error("Error running the pipeline", exc), err=True)
        raise typer.Exit(code=EXIT_FAILURE) from exc
    raise typer.Exit(code=exit_code)
