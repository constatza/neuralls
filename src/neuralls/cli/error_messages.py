"""Shared CLI error rendering helpers."""

from __future__ import annotations

from neuralls.composition.assignments.scaling_points import (
    MissingPointReportError,
    ScalingPointError,
)
from neuralls.composition.pipeline.rerun import rerun_command, run_command
from neuralls.composition.stale_output import StaleOutputError


def error_text(exc: Exception) -> str:
    """The message of ``exc``, and what to do about it where the error alone does not say.

    A stale or missing out gains the command that writes it, and an experiment refused as a
    scaling point the command that writes its report again. The command is added here, not
    where the error is raised: a stage's work does not know the pipeline's layout, so an edit
    to the layout does not rerun it.
    """
    match exc:
        case StaleOutputError(stage=stage):
            return f"{exc}\nRun it again with `{rerun_command(stage)}`."
        case MissingPointReportError(experiment=experiment):
            return f"{exc}\nWrite it with `{run_command(experiment)}`."
        case ScalingPointError(experiment=experiment):
            return (
                f"{exc}\nChange the experiment and write its report again with "
                f"`{run_command(experiment)}`, or take it out of the analysis's points."
            )
        case _:
            return str(exc)


def format_cli_error(command_context: str, exc: Exception) -> str:
    """Render a concise, typed CLI error message."""
    return f"{command_context} [{type(exc).__name__}]: {error_text(exc)}"
