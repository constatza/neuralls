"""Pure path resolution policy for neuralls."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from dlkit.infrastructure.io import url_resolver

from neuralls.shared.constants import DEFAULT_PROJECT_ROOT

CASE_CONFIG_ENV_VAR = "NEURALLS_CASE_CONFIG"
ENV_FILE_ENV_VAR = "NEURALLS_ENV_FILE"
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_WINDOWS_UNC_RE = re.compile(r"^(?:\\\\|//)[^\\/]+[\\/][^\\/]+")


@dataclass(frozen=True, slots=True)
class PathContext:
    """Resolved base paths for an experiment."""

    project_root: Path
    output_root: Path
    processed_root: Path


def is_windows_absolute_path(value: Path | str) -> bool:
    """Return True for Windows drive-letter and UNC absolute paths."""
    text = str(value).strip()
    return bool(_WINDOWS_DRIVE_RE.match(text) or _WINDOWS_UNC_RE.match(text))


def normalize_windows_absolute_path(value: Path | str) -> Path:
    """Normalize a Windows absolute path or reject it on non-Windows hosts."""
    normalized = PureWindowsPath(str(value))
    if os.name == "nt":
        return Path(str(normalized))
    raise ValueError(
        f"Windows absolute path '{normalized.as_posix()}' cannot be used on posix platform. "
        "Use relative paths or platform-specific configuration."
    )


def resolve_local_path(
    value: Path | str,
    *,
    base_dir: Path,
) -> Path:
    """Resolve a local path or local URI against a base directory."""
    if is_windows_absolute_path(value):
        return normalize_windows_absolute_path(value)
    return url_resolver.resolve_local_uri(str(value), base_dir.resolve())


def expand_user_path(value: Path | str) -> Path:
    """Expand ``~`` using the platform's home-directory resolution."""
    return Path(value).expanduser()


def resolve_user_path(value: Path | str) -> Path:
    """Expand ``~`` and resolve to an absolute local path."""
    expanded = expand_user_path(value)
    if is_windows_absolute_path(expanded):
        return normalize_windows_absolute_path(expanded)
    return expanded.resolve()


def require_absolute_user_path(value: Path | str, *, name: str) -> Path:
    """Expand ``~`` and require an absolute path, naming the setting when it is relative.

    Values from environment variables and the stored profile have no file to anchor
    against, and anchoring them at the working directory makes outputs move with ``cd``.
    """
    expanded = expand_user_path(value)
    if is_windows_absolute_path(expanded):
        return normalize_windows_absolute_path(expanded)
    if not expanded.is_absolute():
        raise ValueError(f"{name} must be an absolute path (or start with ~), got {str(value)!r}.")
    return expanded


def resolve_case_config_path(case_config_path: Path | None) -> Path | None:
    """Resolve an explicit case config path or the env override."""
    if case_config_path is not None:
        return resolve_user_path(case_config_path)
    configured_case = os.getenv(CASE_CONFIG_ENV_VAR)
    if configured_case is None or not configured_case.strip():
        return None
    return resolve_user_path(configured_case)


def resolve_env_file_path(env_file: Path | None) -> Path | None:
    """Resolve an explicit env file path or the env override."""
    if env_file is not None:
        return resolve_user_path(env_file)
    configured_env_file = os.getenv(ENV_FILE_ENV_VAR)
    if configured_env_file is None or not configured_env_file.strip():
        return None
    return resolve_user_path(configured_env_file)


def resolve_registry_path(base_dir: Path, relative_or_absolute: Path | str) -> Path:
    """Resolve one registry path against a config directory."""
    return resolve_local_path(relative_or_absolute, base_dir=base_dir)


def resolve_path_context(
    *,
    processed_root: Path | str,
    output_root: Path | str,
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    data_dir_override: Path | str | None = None,
    output_override: Path | str | None = None,
) -> PathContext:
    """Pick experiment roots into a ``PathContext``: overrides win, paths kept as given.

    Every input is already absolute where it comes from disk: settings roots by their
    loaders, ``data_dir`` by the config validators, the output override by its caller.
    """
    return PathContext(
        project_root=Path(project_root),
        output_root=Path(output_override or output_root),
        processed_root=Path(data_dir_override or processed_root),
    )
