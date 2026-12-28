"""The commands that write a missing or stale out, for the CLI to print under the error naming it."""

from __future__ import annotations

from neuralls.composition.stale_output import ExperimentStage
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import subject_address


def rerun_command(stage: ExperimentStage) -> str:
    """The command that runs ``stage`` again even where DVC calls it up to date."""
    return subject_address(stage.key, stage.operation, stage.subject).forced_rerun()


def run_command(key: CaseConfigKey) -> str:
    """The command that brings the experiment ``key`` up to date, its report included."""
    return f"neuralls run {key}"
