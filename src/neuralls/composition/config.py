"""Composition-layer facade for configuration and profile management."""

from __future__ import annotations

from neuralls.platform.config.case_path import CaseConfigPath as CaseConfigPath
from neuralls.platform.config.loaders.family import load_family_config as load_family_config
from neuralls.platform.config.loaders.toml_file import load_raw_toml as load_raw_toml
from neuralls.platform.config.models.dataset_source import DatasetFile as DatasetFile
from neuralls.platform.config.profile import (
    PROFILE_ENV_VAR as PROFILE_ENV_VAR,
    TRACKING_URI_KEY as TRACKING_URI_KEY,
    USER_CONFIG_FILE as USER_CONFIG_FILE,
    ProfileConfig as ProfileConfig,
    delete_profile as delete_profile,
    list_profiles as list_profiles,
    load_profile as load_profile,
    resolve_typed_profile as resolve_typed_profile,
    save_profile as save_profile,
)
from neuralls.platform.config.settings import (
    NeurallsSettings as NeurallsSettings,
    load_case_settings as load_case_settings,
)
from neuralls.platform.tracking.mlflow import (
    resolve_runtime_tracking as resolve_runtime_tracking,
)
