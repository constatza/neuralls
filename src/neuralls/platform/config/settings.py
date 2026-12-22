"""Runtime settings and strict case-based settings loading for neuralls."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, computed_field

from neuralls.platform.config import resolution
from neuralls.platform.config.profile import load_profile, map_roots
from neuralls.platform.config.resolution import (
    require_absolute_user_path,
    resolve_env_file_path,
)
from neuralls.platform.config.tracking_store import TrackingUri

ENV_FILE_ENV_VAR = resolution.ENV_FILE_ENV_VAR


class RootVariable(StrEnum):
    """A data root: set by the variable of this name, written ``${<name>}`` in a config.

    The one list of the root names. The environment, the env file and the profile set
    them; config paths name them as placeholders; a symbolic load stands a sentinel in
    for each (`context.SymbolicRoots`).
    """

    RAW_DIR = "NEURALLS_RAW_DIR"
    PROCESSED_DIR = "NEURALLS_PROCESSED_DIR"
    OUTPUT_DIR = "NEURALLS_OUTPUT_DIR"
    ARCHIVE_DIR = "NEURALLS_ARCHIVE_DIR"

    @property
    def field(self) -> str:
        """The `NeurallsSettings` field holding this root."""
        return self.name.lower()

    @property
    def placeholder(self) -> str:
        """How a config path names this root: ``${NEURALLS_PROCESSED_DIR}``."""
        return f"${{{self.value}}}"


_ROOT_VARIABLE_OF_NAME = {variable.value: variable for variable in RootVariable}


def root_variable_named(name: str) -> RootVariable | None:
    """The data root set by the variable ``name`` (``NEURALLS_RAW_DIR``); None for no root."""
    return _ROOT_VARIABLE_OF_NAME.get(name)


class NeurallsSettings(BaseModel):
    """Runtime roots for processed and output filesystem state, and the profile's tracking store.

    Construction is pure: it reads no environment variable and no file. The loaders
    (`load_case_settings`) read the root variables (`RootVariable`), the
    env file and the profile, expand ``~`` and require absolute roots; a model built in
    memory keeps its paths as given. Code that writes under these roots
    (`resolve_path_context`, `WorkspaceFactory`) trusts them to be absolute, so production
    settings come from a loader; in-memory relative roots are for tests that write nothing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_dir: Path | None = Field(default=None, description="Raw matrices and archives root")
    processed_dir: Path = Field(..., description="Generated datasets root")
    output_dir: Path = Field(..., description="MLflow artifacts, checkpoints, figures root")
    archive_dir: Path | None = Field(
        default=None,
        description=(
            "Write-once checkpoint archive root: training keeps a copy of each checkpoint here, "
            "named by its md5, that outlives the next training of its assignment"
        ),
    )
    tracking_store: TrackingUri | None = Field(
        default=None,
        description=(
            "MLflow tracking store the active profile names. Only `load_case_settings` sets "
            "it, from the profile: no NEURALLS_ variable supplies it."
        ),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def figures_dir(self) -> Path:
        """Figures output directory, derived from output_dir."""
        return self.output_dir / "figures"

    def root(self, variable: RootVariable) -> Path | None:
        """The directory ``variable`` names here; None for an unset optional root."""
        return cast("Path | None", getattr(self, variable.field))


def _strip_optional_quotes(value: str) -> str:
    """Strip one matching pair of surrounding quotes from an env value."""
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        return stripped[1:-1]
    return stripped


def _read_root_overrides_from_env_file(env_file: Path | None) -> dict[str, str]:
    """Parse only the root override variables from one explicit env file."""
    if env_file is None:
        return {}
    values: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        key, sep, raw_value = line.partition("=")
        if not sep:
            continue
        variable = root_variable_named(key.strip())
        if variable is None:
            continue
        values[variable.field] = _strip_optional_quotes(raw_value)
    return values


def _read_root_overrides_from_process_env() -> dict[str, str]:
    """Read root overrides from the current process environment."""
    values: dict[str, str] = {}
    for variable in RootVariable:
        env_value = os.getenv(variable.value)
        if env_value is not None:
            values[variable.field] = env_value
    return values


def _build_case_root_mapping(
    *,
    env_file: Path | None,
    profile_values: dict[str, str],
) -> dict[str, str]:
    """Resolve final runtime roots with strict profile/env precedence."""
    env_file_values = _read_root_overrides_from_env_file(env_file)
    process_env_values = _read_root_overrides_from_process_env()
    return {**profile_values, **env_file_values, **process_env_values}


def _absolute_roots(settings: NeurallsSettings) -> NeurallsSettings:
    """Expand ``~`` in every root and reject a relative one, naming its variable."""
    env_of = {variable.field: variable.value for variable in RootVariable}
    return map_roots(
        settings,
        env_of,
        lambda field, value: require_absolute_user_path(value, name=env_of[field]),
    )


def load_case_settings(
    env_file: Path | None = None,
    profile: str | None = None,
) -> NeurallsSettings:
    """Resolve settings using strict profile < env file < process env precedence.

    The tracking store comes from the profile alone; `MLFLOW_TRACKING_URI` overrides it per
    session (`tracking_store.resolve_tracking`), not here.

    Args:
        env_file: Optional path to an explicit .env file with root overrides.
        profile: Optional profile name to load from the user config. Falls back
            to the ``NEURALLS_PROFILE`` env var, then ``"default"``.

    Returns:
        A fully resolved and validated NeurallsSettings instance.
    """
    env_file_path = resolve_env_file_path(env_file)
    profile_config = load_profile(profile)
    profile_values = profile_config.to_root_mapping() if profile_config else {}
    root_mapping = _build_case_root_mapping(
        env_file=env_file_path,
        profile_values=profile_values,
    )
    tracking_store = profile_config.tracking_store if profile_config else None
    return _absolute_roots(
        NeurallsSettings.model_validate({**root_mapping, "tracking_store": tracking_store})
    )
