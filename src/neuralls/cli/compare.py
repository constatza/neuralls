"""Run every compare method of each given case config, each into its result directory."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import assert_never

import typer
from loguru import logger

from neuralls.cli.batch import expand_case_configs, run_each
from neuralls.cli.errors import fail_workflow
from neuralls.cli.options import CaseConfigsArgument, EnvFileOption, ProfileOption
from neuralls.composition.assignments.comparison_batch import (
    ComparedMethod,
    MethodCompleted,
    MethodFailed,
    run_comparison_batch,
)
from neuralls.composition.config import CaseConfigPath, load_case_settings
from neuralls.composition.generation.default_services import generation_timings_for
from neuralls.shared.constants import EXIT_FAILURE, SYMBOL_CHECKMARK

os.environ.setdefault("MPLBACKEND", "Agg")


def _log_methods(methods: Sequence[ComparedMethod]) -> None:
    """Log each method's result directory and how it ended; exit non-zero if one failed.

    The directory ends in the method's result identifier, so it names the method too.
    """
    failed = [ended for ended in methods if isinstance(ended.outcome, MethodFailed)]
    for ended in methods:
        match ended.outcome:
            case MethodCompleted():
                logger.info("{} {}", SYMBOL_CHECKMARK, ended.directory)
            case MethodFailed(exception_type=exception_type, reason=reason):
                logger.error("x {}: {}: {}", ended.directory, exception_type, reason)
            case unreachable:
                assert_never(unreachable)
    logger.info("Methods: {}, failed: {}", len(methods), len(failed))
    if failed:
        raise typer.Exit(code=EXIT_FAILURE)


def compare_case(
    configs: CaseConfigsArgument,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Run every compare method of each case config, writing results/<case>/<config>/<method>."""

    def run_one(config: Path) -> None:
        try:
            settings = load_case_settings(env_file, profile=profile)
            methods = run_comparison_batch(
                CaseConfigPath.resolve(config),
                settings,
                timings=generation_timings_for(config),
            )
        except Exception as exc:  # noqa: BLE001
            fail_workflow("Comparison workflow", exc)

        _log_methods(methods)

    run_each(expand_case_configs(configs), run_one)
