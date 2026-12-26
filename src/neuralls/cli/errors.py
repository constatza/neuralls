"""Rendering of the exceptions that abort a CLI workflow."""

from __future__ import annotations

import traceback

import typer
from loguru import logger

from neuralls.cli.error_messages import format_cli_error


def report_workflow_failure(operation: str, exc: Exception) -> None:
    """Log and print an uncaught workflow exception with its type and notes."""
    details = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    logger.opt(exception=exc).critical("{} failed", operation)
    typer.echo(format_cli_error(f"{operation} failed", exc), err=True)
    notes = getattr(exc, "__notes__", ())
    if notes:
        typer.echo("\n".join(str(note) for note in notes), err=True)
    elif details != f"{type(exc).__name__}: {exc}":
        typer.echo(details, err=True)
