"""CLI tool for managing neuralls machine-specific profiles."""

from __future__ import annotations

import os

import typer

from neuralls.composition.config import (
    PROFILE_ENV_VAR,
    TRACKING_URI_KEY,
    USER_CONFIG_FILE,
    ProfileConfig,
    delete_profile,
    list_profiles,
    load_case_settings,
    load_profile,
    resolve_runtime_tracking,
    resolve_typed_profile,
    save_profile,
)
from neuralls.shared.constants import LF_NEWLINE

app = typer.Typer(
    name="config",
    help="Manage neuralls machine-specific profile configurations.",
    no_args_is_help=True,
)

_FIELD_MAP = {
    "raw-dir": "raw_dir",
    "processed-dir": "processed_dir",
    "output-dir": "output_dir",
    "archive-dir": "archive_dir",
    "tracking-uri": TRACKING_URI_KEY,
}
"""CLI field name to profile TOML key."""
_UNSET = "(unset)"
"""Shown for a profile that names no tracking store."""
_TEMPLATE = """# neuralls machine profile configuration
# Edit this file directly or use `uv run neuralls config create ...`.
#
# One active default profile:
# [default]
# raw_dir = "/path/to/raw"
# processed_dir = "/path/to/processed"
# output_dir = "/path/to/output"
# archive_dir = "/path/to/checkpoint-archive"
# tracking_uri = "http://localhost:5000"
#
# archive_dir is where training keeps a write-once copy of each checkpoint,
# named by its md5; every pipeline stage and `neuralls train` need it.
#
# tracking_uri is this machine's MLflow store: http://, https:// or
# sqlite:////absolute/path/mlflow.db. Without it, runs go to a sqlite database
# under output_dir. MLFLOW_TRACKING_URI, when set, overrides it.
#
# Optional named profiles:
# [profiles.laptop]
# raw_dir = "/mnt/external/raw"
# processed_dir = "/mnt/external/processed"
# output_dir = "/home/user/laptop-output"
"""


def _active_profile() -> str:
    """Return the active profile name from the environment or ``'default'``."""
    return os.getenv(PROFILE_ENV_VAR) or "default"


def _write_template_config(*, force: bool = False) -> None:
    """Write a commented starter config to the user config path."""
    if USER_CONFIG_FILE.exists() and not force:
        raise FileExistsError(
            f"Config file already exists at {USER_CONFIG_FILE}. Use --force to replace it."
        )
    USER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    USER_CONFIG_FILE.write_text(_TEMPLATE, encoding="utf-8", newline=LF_NEWLINE)


@app.command()
def path() -> None:
    """Print the absolute path to the user config file.

    Example:
        $ uv run neuralls config path
        /home/archer/.config/neuralls/config.toml
    """
    typer.echo(USER_CONFIG_FILE)


@app.command()
def init(
    force: bool = typer.Option(False, "--force", help="Overwrite an existing config file."),
) -> None:
    """Write a commented starter config file to the user config path.

    Example:
        $ uv run neuralls config init
        Wrote starter config to /home/archer/.config/neuralls/config.toml
    """
    try:
        _write_template_config(force=force)
    except FileExistsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Wrote starter config to {USER_CONFIG_FILE}")


@app.command(name="list")
def list_cmd() -> None:
    """List all profiles, marking the active one with ``*``.

    The active profile is determined by the ``NEURALLS_PROFILE`` environment
    variable, falling back to ``"default"``.

    A profile that fails to load is listed with the reason it fails.

    Example:
        $ uv run neuralls config list
          name         raw_dir                      processed_dir                output_dir                   tracking_uri
        * default      /home/archer/raw             /home/archer/processed       /home/archer/outputs         http://localhost:5000
    """
    names = list_profiles()
    if not names:
        typer.echo(
            "No profiles found. Run: uv run neuralls config init or "
            "uv run neuralls config create default --raw-dir ... --processed-dir ... --output-dir ..."
        )
        return

    active = _active_profile()
    typer.echo(
        f"  {'name':<12} {'raw_dir':<28} {'processed_dir':<28} {'output_dir':<28} {TRACKING_URI_KEY}"
    )
    for name in names:
        marker = "*" if name == active else " "
        try:
            profile = load_profile(name)
        except ValueError as exc:  # pydantic's ValidationError is a ValueError
            typer.echo(f"{marker} {name:<12} unreadable: {exc}")
            continue
        if profile is None:
            typer.echo(f"{marker} {name:<12} unreadable: profile not found")
            continue
        typer.echo(
            f"{marker} {name:<12} {profile.raw_dir!s:<28} {profile.processed_dir!s:<28} "
            f"{profile.output_dir!s:<28} {_stored_uri(profile)}"
        )


def _stored_uri(profile: ProfileConfig) -> str:
    """The profile's tracking store as written in its file, or ``(unset)``."""
    return profile.tracking_store.uri if profile.tracking_store is not None else _UNSET


@app.command()
def show(
    name: str | None = typer.Argument(None, help="Profile name. Defaults to the active profile."),
) -> None:
    """Pretty-print a single profile's settings and the tracking store a session would use.

    The last line resolves the store as every session does: ``MLFLOW_TRACKING_URI``, else
    the profile's ``tracking_uri``, else a sqlite database under the output root.

    Args:
        name: Profile name to display. Defaults to the active profile.

    Example:
        $ uv run neuralls config show laptop
        Profile: laptop
          raw_dir:       /mnt/external/raw
          processed_dir: /mnt/external/processed
          output_dir:    /home/archer/laptop-outputs
          tracking_uri:  http://localhost:5000
        Tracking: http://localhost:5000 (from profile)
    """
    resolved = name or _active_profile()
    try:
        profile = load_profile(resolved)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)

    if profile is None:
        typer.echo(f"Profile '{resolved}' not found.", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Profile: {resolved}")
    typer.echo(f"  raw_dir:       {profile.raw_dir}")
    typer.echo(f"  processed_dir: {profile.processed_dir}")
    typer.echo(f"  output_dir:    {profile.output_dir}")
    typer.echo(f"  archive_dir:   {profile.archive_dir}")
    typer.echo(f"  {TRACKING_URI_KEY}:  {_stored_uri(profile)}")
    try:
        settings = load_case_settings(profile=resolved)
        tracking = resolve_runtime_tracking(settings)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Tracking: {tracking.describe()}")


@app.command()
def create(
    name: str = typer.Argument("default", help="Profile name to create."),
    raw_dir: str = typer.Option(..., "--raw-dir", help="Raw matrices and archives root."),
    processed_dir: str = typer.Option(..., "--processed-dir", help="Processed datasets root."),
    output_dir: str = typer.Option(..., "--output-dir", help="Outputs root."),
    archive_dir: str | None = typer.Option(
        None, "--archive-dir", help="Write-once checkpoint archive root."
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        help="MLflow store (http://, https:// or sqlite:////abs/path). Default: sqlite under the output root.",
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite if the profile already exists."),
) -> None:
    """Create a new named profile.

    Args:
        name: Profile name. Defaults to ``"default"``.
        raw_dir: Raw matrices and archives root directory.
        processed_dir: Processed datasets root directory.
        output_dir: Outputs (MLflow, checkpoints) root directory.
        archive_dir: Write-once checkpoint archive root; training refuses to run without it.
        tracking_uri: MLflow tracking store of this machine; ``None`` tracks to a sqlite
            database under ``output_dir``.
        force: When ``True``, overwrite an existing profile with the same name.

    Example:
        $ uv run neuralls config create laptop --raw-dir /mnt/raw --processed-dir /mnt/data --output-dir /mnt/out
        Profile 'laptop' written to /home/archer/.config/neuralls/config.toml
    """
    try:
        profile = resolve_typed_profile(
            ProfileConfig.model_validate(
                {
                    "raw_dir": raw_dir,
                    "processed_dir": processed_dir,
                    "output_dir": output_dir,
                    "archive_dir": archive_dir,
                    TRACKING_URI_KEY: tracking_uri,
                }
            )
        )
        save_profile(name, profile, overwrite=force)
    except ValueError as exc:  # pydantic's ValidationError is a ValueError
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except FileExistsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Profile '{name}' written to {USER_CONFIG_FILE}")


@app.command(name="set")
def set_cmd(
    field: str = typer.Argument(
        ...,
        help=(
            "Field to update: 'raw-dir', 'processed-dir', 'output-dir', 'archive-dir' or "
            "'tracking-uri'."
        ),
    ),
    value: str = typer.Argument(..., help="New path, or MLflow store URI for 'tracking-uri'."),
    name: str | None = typer.Argument(None, help="Profile name. Defaults to the active profile."),
) -> None:
    """Overwrite a single field in an existing profile.

    Args:
        field: Which field to update: ``"raw-dir"``, ``"processed-dir"``, ``"output-dir"``,
            ``"archive-dir"`` or ``"tracking-uri"``.
        value: The new path, or tracking URI, replacing the existing field value.
        name: Profile name. Defaults to the active profile.

    Example:
        $ uv run neuralls config set output-dir /new/outputs laptop
        $ uv run neuralls config set tracking-uri http://localhost:5000
    """
    if field not in _FIELD_MAP:
        typer.echo(
            f"Invalid field '{field}'. Choose from: {', '.join(sorted(_FIELD_MAP))}", err=True
        )
        raise typer.Exit(code=1)

    resolved_name = name or _active_profile()
    try:
        existing = load_profile(resolved_name)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)

    if existing is None:
        typer.echo(f"Profile '{resolved_name}' not found.", err=True)
        raise typer.Exit(code=1)

    key = _FIELD_MAP[field]
    updated_data = existing.model_dump(by_alias=True)
    updated_data[key] = value
    try:
        updated = resolve_typed_profile(ProfileConfig.model_validate(updated_data))
    except ValueError as exc:  # pydantic's ValidationError is a ValueError
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    save_profile(resolved_name, updated, overwrite=True)
    typer.echo(
        f"Profile '{resolved_name}' updated: {key} = {updated.model_dump(by_alias=True)[key]}"
    )


@app.command()
def delete(
    name: str = typer.Argument(..., help="Profile name to delete."),
) -> None:
    """Delete a named profile.

    The ``"default"`` profile cannot be deleted. Named profiles are removed
    from ``[profiles.<name>]`` in the user config file.

    Args:
        name: Profile name to remove.

    Example:
        $ uv run neuralls config delete old-laptop
        Profile 'old-laptop' deleted.
    """
    if name == "default":
        typer.echo("Cannot delete the 'default' profile.", err=True)
        raise typer.Exit(code=1)

    try:
        delete_profile(name)
    except (KeyError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Profile '{name}' deleted.")
