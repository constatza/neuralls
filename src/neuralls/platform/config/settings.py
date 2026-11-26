"""Runtime settings and strict case-based settings loading for neuralls."""

from __future__ import annotations

import os
from pathlib import Path

import psutil
from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

from neuralls.platform.config import resolution
from neuralls.platform.config.profile import load_profile, map_roots
from neuralls.platform.config.resolution import (
    require_absolute_user_path,
    resolve_env_file_path,
)

CASE_CONFIG_ENV_VAR = resolution.CASE_CONFIG_ENV_VAR
ENV_FILE_ENV_VAR = resolution.ENV_FILE_ENV_VAR
_ENV_TO_FIELD = {
    "NEURALLS_RAW_DIR": "raw_dir",
    "NEURALLS_PROCESSED_DIR": "processed_dir",
    "NEURALLS_OUTPUT_DIR": "output_dir",
}
GENERATION_WORKERS_ENV_VAR = "NEURALLS_GENERATION_WORKERS"
_GENERATION_WORKERS_FIELD = "generation_workers"


def _default_generation_workers() -> int:
    """One generation worker per physical core, and no more than the CPUs this process may use.

    A worker traces CG trajectories on one torch thread, a chain of small Python-dispatched
    kernels. An SMT sibling shares its core's execution units, so a second worker per core
    adds contention rather than throughput: on a 6-core, 12-thread CPU, 6 workers generate
    faster than 12. An unknown core count falls back to the usable CPU count.
    """
    usable = os.process_cpu_count() or 1
    physical = psutil.cpu_count(logical=False)
    return min(physical, usable) if physical else usable


class NeurallsSettings(BaseSettings):
    """Runtime roots for processed and output filesystem state.

    Construction is pure: the loaders (`get_settings`, `load_case_settings`) expand ``~``
    and require absolute roots; a model built in memory keeps its paths as given. Code
    that writes under these roots (`resolve_path_context`, `WorkspaceFactory`) trusts them
    to be absolute, so production settings come from a loader; in-memory relative roots
    are for tests that write nothing.
    """

    model_config = SettingsConfigDict(
        env_prefix="NEURALLS_",
        extra="forbid",
        frozen=True,
    )

    raw_dir: Path | None = Field(default=None, description="Raw matrices and archives root")
    processed_dir: Path = Field(..., description="Generated datasets root")
    output_dir: Path = Field(..., description="MLflow artifacts, checkpoints, figures root")
    generation_workers: int = Field(
        default_factory=_default_generation_workers,
        ge=1,
        description=(
            "Processes that trace dataset-generation CG trajectories "
            "(NEURALLS_GENERATION_WORKERS); the generated rows do not depend on it"
        ),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def figures_dir(self) -> Path:
        """Figures output directory, derived from output_dir."""
        return self.output_dir / "figures"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mlruns_dir(self) -> Path:
        """MLflow runs directory, derived from output_dir."""
        return self.output_dir / "mlruns"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mlartifacts_dir(self) -> Path:
        """MLflow artifacts directory, derived from output_dir."""
        return self.output_dir / "mlartifacts"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mlflow_tracking_uri(self) -> str:
        """SQLite tracking URI, derived from mlruns_dir. Uses posix slashes for cross-platform compat."""
        db = self.mlruns_dir / "mlflow.db"
        return f"sqlite:///{db.as_posix()}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mlflow_artifact_location(self) -> str:
        """MLflow artifact storage path using OS-native separators. UNC paths require backslashes on Windows; as_posix() would corrupt them to double-slash form."""
        return str(self.mlartifacts_dir)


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
        normalized_key = key.strip()
        field_name = _ENV_TO_FIELD.get(normalized_key)
        if field_name is None:
            continue
        values[field_name] = _strip_optional_quotes(raw_value)
    return values


def _read_root_overrides_from_process_env() -> dict[str, str]:
    """Read root overrides from the current process environment."""
    values: dict[str, str] = {}
    for env_name, field_name in _ENV_TO_FIELD.items():
        env_value = os.getenv(env_name)
        if env_value is not None:
            values[field_name] = env_value
    return values


def _read_generation_workers_from_process_env() -> dict[str, str]:
    """Read the generation worker count override from the current process environment."""
    env_value = os.getenv(GENERATION_WORKERS_ENV_VAR)
    return {} if env_value is None else {_GENERATION_WORKERS_FIELD: env_value}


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
    env_of = {field: env for env, field in _ENV_TO_FIELD.items()}
    return map_roots(
        settings,
        env_of,
        lambda field, value: require_absolute_user_path(value, name=env_of[field]),
    )


def get_settings(env_file: Path | None = None) -> NeurallsSettings:
    """Load settings from one explicit env file or from process env only."""
    return _absolute_roots(NeurallsSettings(_env_file=resolve_env_file_path(env_file)))


def load_case_settings(
    env_file: Path | None = None,
    profile: str | None = None,
) -> NeurallsSettings:
    """Resolve settings using strict profile < env file < process env precedence.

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
    return _absolute_roots(
        NeurallsSettings.model_validate(
            {**root_mapping, **_read_generation_workers_from_process_env()}
        )
    )
