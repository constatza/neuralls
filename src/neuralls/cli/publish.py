"""Log each report directory and the results it read into this machine's tracking store."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, assert_never

import typer
from loguru import logger

from neuralls.cli.errors import report_workflow_failure
from neuralls.cli.options import EnvFileOption, ProfileOption
from neuralls.composition.config import load_case_settings
from neuralls.composition.publishing.publish import (
    AlreadyPublished,
    Published,
    publish_report_directory,
)
from neuralls.composition.publishing.verified_report import Superseded
from neuralls.shared.constants import EXIT_FAILURE

ReportDirectoriesArgument = Annotated[
    list[Path],
    typer.Argument(
        help="Report directories, reports/<case>/<config> of the checkout; published in order.",
        show_default=False,
        exists=True,
        file_okay=False,
    ),
]


def _publish(directory: Path, env_file: Path | None, profile: str | None) -> bool:
    """Publish one report directory; whether it ended without an error."""
    try:
        settings = load_case_settings(env_file, profile=profile)
        outcome = publish_report_directory(directory, settings)
    except Exception as exc:  # noqa: BLE001
        report_workflow_failure(f"Publishing {directory}", exc)
        return False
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
    return True


def publish_reports(
    directories: ReportDirectoriesArgument,
    env_file: EnvFileOption = None,
    profile: ProfileOption = None,
) -> None:
    """Publish reports/<case>/<config> as a session of the experiment neuralls/<case>/<config>.

    A report that fails does not stop the ones after it; the command then exits with a failure.
    """
    ended_well = [
        _publish(directory, env_file, profile) for directory in dict.fromkeys(directories)
    ]
    if not all(ended_well):
        raise typer.Exit(code=EXIT_FAILURE)
