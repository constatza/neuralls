"""Shared CLI error rendering helpers."""

from __future__ import annotations

from neuralls.composition.assignments.scaling_points import MissingPointReportError
from neuralls.composition.pipeline.rerun import rerun_command, run_command
from neuralls.composition.stale_output import StaleOutputError


def error_text(exc: Exception) -> str:
    """The message of ``exc``, and for a stale or missing out the command that writes it.

    The command is added here, not where the error is raised: a stage's work does not know the
    pipeline's layout, so an edit to the layout does not rerun it.
    """
    match exc:
        case StaleOutputError(stage=stage):
            return f"{exc}\nRun it again with `{rerun_command(stage)}`."
        case MissingPointReportError(experiment=experiment):
            return f"{exc}\nWrite it with `{run_command(experiment)}`."
        case _:
            return str(exc)


def format_cli_error(command_context: str, exc: Exception) -> str:
    """Render a concise, typed CLI error message."""
    return f"{command_context} [{type(exc).__name__}]: {error_text(exc)}"
