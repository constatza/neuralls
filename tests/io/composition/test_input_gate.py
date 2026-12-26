"""Comparison refuses datasets not generated, partly rebuilt, without provenance or a split."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from neuralls.composition.comparison import config_assembler
from neuralls.composition.comparison.input_gate import require_current_inputs
from neuralls.composition.generation.dataset_builder import start_build
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason
from tests.dataset_support import generate_config

type ConfigFactory = Callable[..., DataConfigFile]


@pytest.fixture
def served_config(monkeypatch: pytest.MonkeyPatch) -> list[DataConfigFile]:
    """The gate reads whichever config this list holds, standing in for the registry."""
    served: list[DataConfigFile] = []
    monkeypatch.setattr(
        config_assembler, "resolve_dataset_source", lambda *_args: DatasetFile(Path("ds.toml"))
    )
    monkeypatch.setattr(config_assembler, "load_data_config", lambda *_args: served[0])
    return served


@pytest.fixture
def data_dir(data_config: DataConfigFile) -> Path:
    """Where the config's dataset goes."""
    assert data_config.output.data_dir is not None
    return data_config.output.data_dir


def _gate(config: DataConfigFile) -> None:
    require_current_inputs(MagicMock(), Path("."), MagicMock(), [config.id])


def test_a_dataset_never_generated_asks_for_generation(
    data_config: DataConfigFile, served_config: list[DataConfigFile]
) -> None:
    served_config.append(data_config)

    with pytest.raises(StageInputsStale) as raised:
        _gate(data_config)
    assert raised.value.reason is StageInputsStaleReason.NOT_GENERATED


def test_a_rebuild_that_died_part_way_is_refused_despite_the_previous_split(
    data_config: DataConfigFile, served_config: list[DataConfigFile], data_dir: Path
) -> None:
    served_config.append(data_config)
    generate_config(data_config, data_dir)
    with start_build(data_dir / data_config.id, data_config.output.dataset_format):
        """The build ends here, before it wrote anything but its mark."""

    with pytest.raises(StageInputsStale) as raised:
        _gate(data_config)
    assert raised.value.reason is StageInputsStaleReason.GENERATION_INCOMPLETE


def test_a_generated_dataset_with_a_pinned_split_passes_the_gate(
    data_config: DataConfigFile, served_config: list[DataConfigFile], data_dir: Path
) -> None:
    served_config.append(data_config)
    generate_config(data_config, data_dir)

    _gate(data_config)
