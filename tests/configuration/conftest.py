"""Fixtures shared by the configuration tests."""

from __future__ import annotations

import copy
from collections.abc import Callable

import pytest

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.models.experiments import CaseConfig
from tests.comparison_support import (
    VIRTUAL_CASE_PATH,
    VIRTUAL_HOME,
    dataset_config_named_by_stem,
    virtual_settings,
)

type CaseParser = Callable[[dict[str, object]], CaseConfig]


@pytest.fixture
def parse_case() -> CaseParser:
    """Parse a raw case mapping in memory, each dataset's id being its file's stem."""
    ctx = ConfigContext(
        config_path=VIRTUAL_CASE_PATH, settings=virtual_settings(), home_dir=VIRTUAL_HOME
    )

    def _parse(raw: dict[str, object]) -> CaseConfig:
        return parse_case_config(copy.deepcopy(raw), ctx, dataset_config_named_by_stem)

    return _parse
