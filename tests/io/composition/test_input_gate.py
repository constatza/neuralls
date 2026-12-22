"""Comparison refuses datasets not generated, partly rebuilt, without provenance or a split."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from neuralls.composition.comparison import config_assembler
from neuralls.composition.comparison.input_gate import require_current_inputs
from neuralls.composition.generation import dataset_builder
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.processing import process_config
from neuralls.composition.generation.split_pinning import pin_split, plan_split
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.storage.dataset_readers import load_matrix_sample_index
from neuralls.shared.constants import REGENERATE_DATASETS_COMMAND, SPLIT_FILENAME
from neuralls.shared.digest import content_digest
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason
from tests.dataset_support import strip_provenance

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


def _gate(config: DataConfigFile) -> None:
    require_current_inputs(MagicMock(), Path("."), MagicMock(), [config.id])


def _generate_and_pin(config: DataConfigFile) -> Path:
    dataset_dir = process_config(config).directory
    split = plan_split(load_matrix_sample_index(dataset_dir), config.split)
    pin_split(dataset_dir, split, config.split, FS_SPLIT_STORE)
    return dataset_dir


def test_a_dataset_never_generated_asks_for_generation(
    data_config: DataConfigFile, served_config: list[DataConfigFile]
) -> None:
    served_config.append(data_config)

    with pytest.raises(StageInputsStale) as raised:
        _gate(data_config)
    assert raised.value.reason is StageInputsStaleReason.NOT_GENERATED


class _BuildInterruptedError(RuntimeError):
    """Stands in for whatever kills a build after it opened its store."""


def _interrupted_writer(*_args: object) -> tuple[()]:
    raise _BuildInterruptedError


def test_a_rebuild_that_died_part_way_is_refused_despite_the_previous_split(
    data_config: DataConfigFile,
    served_config: list[DataConfigFile],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served_config.append(data_config)
    _generate_and_pin(data_config)
    monkeypatch.setattr(dataset_builder, "_streamed_writer_for", lambda *_args: _interrupted_writer)
    with pytest.raises(_BuildInterruptedError):
        process_config(data_config)

    with pytest.raises(StageInputsStale) as raised:
        _gate(data_config)
    assert raised.value.reason is StageInputsStaleReason.GENERATION_INCOMPLETE


def test_a_missing_split_asks_for_generation(
    data_config: DataConfigFile, served_config: list[DataConfigFile]
) -> None:
    served_config.append(data_config)
    dataset_dir = _generate_and_pin(data_config)

    (dataset_dir / SPLIT_FILENAME).unlink()

    with pytest.raises(StageInputsStale) as raised:
        _gate(data_config)
    assert raised.value.reason is StageInputsStaleReason.SPLIT_MISSING


def test_a_dataset_generated_before_provenance_existed_is_stale_and_names_the_command(
    data_config: DataConfigFile, served_config: list[DataConfigFile]
) -> None:
    served_config.append(data_config)
    dataset_dir = _generate_and_pin(data_config)
    strip_provenance(dataset_dir)

    with pytest.raises(StageInputsStale) as raised:
        _gate(data_config)
    assert raised.value.reason is StageInputsStaleReason.NO_PROVENANCE
    assert str(raised.value) == (
        f"Dataset 'ds' at '{dataset_dir}' has no scientific provenance (it was generated before "
        f"provenance was recorded): run `{REGENERATE_DATASETS_COMMAND}` to rewrite it."
    )


def test_the_gate_reports_what_the_pinned_split_holds_out(
    data_config: DataConfigFile, served_config: list[DataConfigFile]
) -> None:
    served_config.append(data_config)
    dataset_dir = _generate_and_pin(data_config)
    split = FS_SPLIT_STORE.read(dataset_dir)
    assert split is not None

    (record,) = require_current_inputs(MagicMock(), Path("."), MagicMock(), [data_config.id])

    assert record.dataset == data_config.id
    assert (record.train_rows, record.validation_rows, record.test_rows) == (
        len(split.train),
        len(split.validation),
        len(split.test),
    )
    assert record.split_digest == content_digest(dataset_dir / SPLIT_FILENAME)
