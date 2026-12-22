"""Write the report of each case config from its methods' result directories."""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger

from neuralls.cli.batch import expand_case_configs, run_each
from neuralls.cli.errors import fail_workflow
from neuralls.cli.options import CaseConfigsArgument, EnvFileOption, ProfileOption
from neuralls.composition.assignments.comparison_report import run_case_report
from neuralls.composition.config import CaseConfigPath, load_case_settings

os.environ.setdefault("MPLBACKEND", "Agg")


def report_case(
    configs: CaseConfigsArgument,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Write reports/<case>/<config> of each case config from results/<case>/<config>."""

    def run_one(config: Path) -> None:
        try:
            settings = load_case_settings(env_file, profile=profile)
            report_dir = run_case_report(CaseConfigPath.resolve(config), settings)
        except Exception as exc:  # noqa: BLE001
            fail_workflow("Report workflow", exc)
        logger.info("Wrote report {}.", report_dir)

    run_each(expand_case_configs(configs), run_one)
