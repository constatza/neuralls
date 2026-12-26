"""Evaluate the trained assignments of a case config."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from neuralls.cli.error_messages import error_text
from neuralls.cli.options import EnvFileOption, ProfileOption
from neuralls.composition.assignments.evaluation import eval_batch
from neuralls.composition.assignments.evaluation_metric_report import write_eval_metric_report
from neuralls.composition.config import CaseConfigPath, load_case_config, load_case_settings
from neuralls.composition.tracking.services import MLFLOW_TRACKING
from neuralls.shared.constants import EXIT_FAILURE


def evaluate_case(
    config: Annotated[Path, typer.Argument(help="Path to a case config TOML.", exists=True)],
    metric: Annotated[
        str, typer.Option(help="Evaluation metric key to plot across assignments.")
    ] = "mae",
    assignment: Annotated[
        list[str] | None,
        typer.Option(
            "--assignment",
            help="Assignment id to evaluate. Repeat to evaluate multiple assignments.",
        ),
    ] = None,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Evaluate the case's trained models on their datasets' pinned test rows.

    Each assignment's metrics and figures go to `evals/` under the output root; the metric
    plot over all of them and the label map are logged to MLflow only.
    """
    try:
        settings = load_case_settings(env_file, profile=profile)
        case = CaseConfigPath.resolve(config)
        batch = eval_batch(
            cfg=load_case_config(case.path, settings),
            case_config_path=case,
            settings=settings,
            assignment_ids=assignment,
            tracking=MLFLOW_TRACKING,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error during batch evaluation: {error_text(exc)}", err=True)
        raise typer.Exit(code=EXIT_FAILURE) from exc

    if write_eval_metric_report(batch, metric=metric):
        typer.echo(f"Logged batch metric plot for '{metric}' to MLflow run {batch.parent_run_id}.")
    else:
        typer.echo(f"No data to plot for metric '{metric}'.", err=True)

    typer.echo(f"Logged eval label map to MLflow run {batch.parent_run_id}.")
    if batch.failed:
        typer.echo(f"Evaluation of {', '.join(batch.failed)} failed; see the log above.", err=True)
        raise typer.Exit(code=EXIT_FAILURE)
