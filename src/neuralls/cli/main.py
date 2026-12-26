"""Public root CLI for neuralls."""

from __future__ import annotations

import typer

from neuralls.cli.config import app as config_app
from neuralls.cli.eval import evaluate_case
from neuralls.cli.pipeline import app as pipeline_app
from neuralls.cli.publish import publish_reports
from neuralls.cli.run import run
from neuralls.cli.stage import stage

app = typer.Typer(
    help="Neural preconditioner experiments, run as a DVC pipeline.",
    no_args_is_help=True,
)

app.add_typer(config_app, name="config")
app.add_typer(pipeline_app, name="pipeline")
app.command("run")(run)
app.command("stage")(stage)
app.command("eval")(evaluate_case)
app.command("publish")(publish_reports)
