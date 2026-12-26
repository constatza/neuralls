"""Log each report directory and the results it read into this machine's tracking store."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, assert_never

import typer
from loguru import logger

from neuralls.cli.batch import run_each
from neuralls.cli.errors import fail_workflow
from neuralls.cli.options import EnvFileOption, ProfileOption
from neuralls.composition.config import load_case_settings
from neuralls.composition.publishing.publish import (
    AlreadyPublished,
    Published,
    Superseded,
    publish_report_directory,
)

ReportDirectoriesArgument = Annotated[
    list[Path],
    typer.Argument(
        help="Report directories, reports/<case>/<config> of the checkout; published in order.",
        show_default=False,
        exists=True,
        file_okay=False,
    ),
]


def publish_reports(
    directories: ReportDirectoriesArgument,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Publish reports/<case>/<config> as a session of the experiment neuralls/<case>/<config>."""

    def publish_one(directory: Path) -> None:
        try:
            settings = load_case_settings(env_file, profile=profile)
            outcome = publish_report_directory(directory, settings)
        except Exception as exc:  # noqa: BLE001
            fail_workflow("Publish workflow", exc)
        match outcome:
            case Published(session_run_id=run_id):
                logger.info("Published {} as session run {}.", directory, run_id)
            case AlreadyPublished(session_run_id=run_id):
                logger.info("{} is already published as session run {}.", directory, run_id)
            case Superseded(newer=newer):
                logger.info(
                    "Skipped {}: stage '{}' wrote '{}' again after stage '{}' read it. "
                    "The report is published once `neuralls run` has brought it up to date.",
                    directory,
                    newer.writer.value,
                    newer.path,
                    newer.reader.value,
                )
            case unreachable:
                assert_never(unreachable)

    run_each(list(dict.fromkeys(directories)), publish_one)
