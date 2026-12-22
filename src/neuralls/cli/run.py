"""Run the full generate-train-compare pipeline for each given case config."""

from __future__ import annotations

from pathlib import Path

import typer

from neuralls.cli.batch import expand_case_configs, run_each
from neuralls.cli.errors import fail_workflow
from neuralls.cli.options import (
    CaseConfigsArgument,
    EnvFileOption,
    ProfileOption,
)
from neuralls.composition.assignments.case_pipeline import run_case_pipeline
from neuralls.composition.assignments.comparison_batch import MethodFailed
from neuralls.composition.config import CaseConfigPath, load_case_settings
from neuralls.composition.display import assignment_label
from neuralls.composition.generation.default_services import generation_timings_for
from neuralls.composition.tracking.services import MLFLOW_TRACKING
from neuralls.shared.constants import EXIT_FAILURE


def run_case_pipeline_command(
    configs: CaseConfigsArgument,
    force_train: bool = typer.Option(
        False,
        "--force-train",
        help="Retrain every assignment even if a completed MLflow run already exists.",
    ),
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Generate datasets, train every assignment, and run comparisons for each case config."""

    def run_one(config: Path) -> None:
        try:
            settings = load_case_settings(env_file, profile=profile)
            typer.echo(f"Running case pipeline from: {config}")
            results, compared = run_case_pipeline(
                case_config_path=CaseConfigPath.resolve(config),
                settings=settings,
                force_train=force_train,
                tracking=MLFLOW_TRACKING,
                timings=generation_timings_for(config),
            )
        except Exception as exc:  # noqa: BLE001
            fail_workflow("Case pipeline", exc)

        typer.echo("")
        typer.echo("Summary")
        typer.echo("=" * 80)
        typer.echo(f"Completed {len(results)} assignments:")
        for result in results:
            status = "SUCCESS" if result.is_success else "FAILED"
            detail = f" ({result.error})" if result.error else ""
            typer.echo(f"  {status} {assignment_label(result)}{detail}")

        if compared:
            typer.echo(f"Compared {len(compared)} methods:")
            for ended in compared:
                status = "FAILED" if isinstance(ended.outcome, MethodFailed) else "SUCCESS"
                typer.echo(f"  {status} {ended.directory}")

        failures = [result for result in results if not result.is_success]
        failed_comparisons = [
            method for method in compared if isinstance(method.outcome, MethodFailed)
        ]
        if failures or failed_comparisons:
            raise typer.Exit(code=EXIT_FAILURE)

    run_each(expand_case_configs(configs), run_one)
