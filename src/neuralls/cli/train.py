"""Train every assignment declared in each given case config."""

from __future__ import annotations

from pathlib import Path

import typer

from neuralls.cli.batch import expand_case_configs, run_each
from neuralls.cli.options import CaseConfigsArgument, EnvFileOption, ProfileOption
from neuralls.composition.assignments.training_batch import TrainingFailed, train_case
from neuralls.composition.config import CaseConfigPath, load_case_settings
from neuralls.shared.constants import EXIT_FAILURE


def train_case_batch(
    configs: CaseConfigsArgument,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Train each train unit of a case: one checkpoint and fit record per assignment.

    Each unit's outcome is logged by what it trains as it finishes; the command fails when any
    unit failed.
    """

    def run_one(config: Path) -> None:
        try:
            settings = load_case_settings(env_file, profile=profile)
            outcomes = train_case(CaseConfigPath.resolve(config), settings)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            typer.echo(f"Error during batch training: {exc}", err=True)
            raise typer.Exit(code=EXIT_FAILURE) from exc
        failed = sum(isinstance(outcome, TrainingFailed) for outcome in outcomes)
        if failed:
            typer.echo(f"{failed} of {len(outcomes)} assignments failed.", err=True)
            raise typer.Exit(code=EXIT_FAILURE)

    run_each(expand_case_configs(configs), run_one)
