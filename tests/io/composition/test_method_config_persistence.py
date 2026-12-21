"""A persisted method config reads back into the config it was written from."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.comparison.models import canonical_method_config
from neuralls.platform.config.models.dataset_source import (
    DatasetFile,
    DatasetSource,
    SweepMember,
)
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    parse_preconditioner_config,
)

_SWEEP_SPEC = """\
id = "ds"
[generation]
seed = 1
[[generation.strategy]]
name = "cg_errors"
samples = [10, 20]
"""


def _dataset_file(directory: Path) -> DatasetSource:
    path = directory / "data.toml"
    path.write_text('id = "data"\n', encoding="utf-8")
    return DatasetFile(path)


def _sweep_member(directory: Path) -> DatasetSource:
    spec = directory / "ds.sweep.toml"
    spec.write_text(_SWEEP_SPEC, encoding="utf-8")
    return SweepMember(spec, 20)


@pytest.mark.parametrize("write_source", [_dataset_file, _sweep_member], ids=["file", "sweep"])
def test_a_persisted_neural_method_reads_back_its_dataset_source(
    tmp_path: Path, write_source: Callable[[Path], DatasetSource]
) -> None:
    source = write_source(tmp_path)
    config = NeuralPreconditionerConfig(assignment="a", data_source=source)

    stored = tomllib.loads(tomli_w.dumps(canonical_method_config(config)))
    stored.pop("name")
    restored = parse_preconditioner_config(stored)

    assert isinstance(restored, NeuralPreconditionerConfig)
    assert restored.data_source == source
