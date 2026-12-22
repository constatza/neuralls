"""Run every comparison profile declared in each given case config."""

from __future__ import annotations

import os
from pathlib import Path
from typing import assert_never

import typer
from loguru import logger

from neuralls.cli.batch import expand_case_configs, run_each
from neuralls.cli.errors import fail_workflow
from neuralls.cli.options import CaseConfigsArgument, EnvFileOption, ForceOption, ProfileOption
from neuralls.composition.assignments.comparison_batch import run_comparison_batch
from neuralls.composition.comparison.models import (
    ComparisonCompleted,
    ComparisonEntryFailed,
    ComparisonOutcome,
    ComparisonParams,
    ComparisonReused,
)
from neuralls.composition.config import CaseConfigPath, load_case_settings
from neuralls.composition.display import comparison_label
from neuralls.composition.generation.default_services import generation_timings_for
from neuralls.composition.tracking.services import MLFLOW_TRACKING
from neuralls.shared.constants import EXIT_FAILURE, SYMBOL_CHECKMARK

os.environ.setdefault("MPLBACKEND", "Agg")


def _log_summary(summary: str) -> None:
    if summary:
        logger.info("=" * 60)
        logger.info(summary)
        logger.info("=" * 60)


def _log_outcomes(outcomes: list[ComparisonOutcome]) -> None:
    successful = [
        outcome
        for outcome in outcomes
        if isinstance(outcome, (ComparisonCompleted, ComparisonReused))
    ]
    failed = [outcome for outcome in outcomes if isinstance(outcome, ComparisonEntryFailed)]
    partial = [outcome for outcome in successful if outcome.warnings]

    for outcome in outcomes:
        logger.info("=" * 80)
        logger.info(comparison_label(outcome.run))
        logger.info("=" * 80)
        for warning in outcome.warnings:
            logger.warning(warning)
        match outcome:
            case ComparisonEntryFailed(reason=reason):
                logger.error(f"Comparison failed: {reason}")
            case ComparisonCompleted(summary=summary):
                _log_summary(summary)
            case ComparisonReused():
                logger.info("Using existing MLflow comparison result (skipped rerun).")
            case unreachable:
                assert_never(unreachable)

    logger.info("")
    logger.info("=" * 80)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total comparisons: {len(outcomes)}")
    logger.info(f"Successful: {len(successful)}")
    logger.info(f"Failed: {len(failed)}")
    if failed:
        for item in failed:
            logger.error(f"  x {comparison_label(item.run)}: {item.reason}")
        raise typer.Exit(code=EXIT_FAILURE)
    if partial:
        logger.warning(
            f"{len(partial)}/{len(successful)} comparisons completed with skipped "
            "preconditioners — see warnings above for what was dropped."
        )
        return
    logger.info(f"{SYMBOL_CHECKMARK} All comparisons completed successfully!")


def compare_case(
    configs: CaseConfigsArgument,
    force: ForceOption = False,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Benchmark classical and neural preconditioners for each case config."""

    def run_one(config: Path) -> None:
        params = ComparisonParams(force=force)

        try:
            settings = load_case_settings(env_file, profile=profile)
            outcomes = run_comparison_batch(
                CaseConfigPath.resolve(config),
                params,
                settings,
                tracking=MLFLOW_TRACKING,
                timings=generation_timings_for(config),
            )
        except Exception as exc:  # noqa: BLE001
            fail_workflow("Comparison workflow", exc)

        _log_outcomes(outcomes)

    run_each(expand_case_configs(configs), run_one)
