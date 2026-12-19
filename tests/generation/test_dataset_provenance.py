"""A dataset config reaches the generation context: its source problem, as a plain label,
and the source and generation fields that steer the streams."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.generation._context_builder import _build_context
from neuralls.domain.generation.sample_ids import EnumerateBy
from neuralls.domain.generation.specs import SourceSpec
from neuralls.domain.presentation.provenance import DatasetSourceProvenance
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    OutputConfig,
    SourceConfig,
    StrategyConfig,
)
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.system_scaling import NoScaling

DATA_DIR = Path("datasets")


def test_source_problem_name_must_be_a_plain_label() -> None:
    from pydantic import ValidationError

    assert SourceConfig(matrix_path="m.mtx", problem="Spectral 3D field").problem == (
        "Spectral 3D field"
    )
    with pytest.raises(ValidationError):
        SourceConfig(matrix_path="m.mtx", problem="spectral_3d_field")


def _config(problem: str | None) -> DataConfigFile:
    """A resolved config; the matrix path and output directory are only stored, never opened."""
    return DataConfigFile(
        id="ds",
        source=SourceConfig(matrix_path="unopened/*.mtx", problem=problem),
        generation=GenerationConfig(
            scaling=NoScaling(), strategy=[StrategyConfig(name="neutral_ones", samples=1)]
        ),
        output=OutputConfig(data_dir=DATA_DIR),
    )


@pytest.fixture
def streamed_config() -> DataConfigFile:
    """Every threaded field set away from its default, so a dropped one shows."""
    return DataConfigFile(
        id="ds",
        source=SourceConfig(
            matrix_path="unopened/*.mtx",
            problem="Spectral 3D field",
            solutions_path="unopened/solutions/*.npz",
            enumerate_by=EnumerateBy.MTIME,
            exclude_indices=(3,),
        ),
        generation=GenerationConfig(
            scaling=NoScaling(),
            seed=7,
            shuffle=False,
            strategy=[StrategyConfig(name="neutral_ones", samples=1)],
        ),
        output=OutputConfig(data_dir=DATA_DIR),
    )


def test_context_threads_source_and_generation_fields(streamed_config: DataConfigFile) -> None:
    """Kills: a config field dropped between ``[source]``/``[generation]`` and the streams."""
    context, _ = _build_context(config=streamed_config)

    assert (
        context.dataset_dir,
        context.solutions_path,
        context.seed,
        context.shuffle,
        context.replacement,
    ) == (DATA_DIR / "ds", "unopened/solutions/*.npz", 7, False, False)
    assert context.source_spec(rhs_path="unopened/rhs/*.npy") == SourceSpec(
        matrix_path="unopened/*.mtx",
        rhs_path="unopened/rhs/*.npy",
        enumerate_by=EnumerateBy.MTIME,
        exclude_indices=(3,),
    )


def test_context_carries_the_configured_problem_as_provenance() -> None:
    named, _ = _build_context(config=_config("Spectral 3D field"))

    assert named.source_provenance == DatasetSourceProvenance(
        ScientificDescription("Spectral 3D field")
    )


def test_a_config_without_a_problem_cannot_start_generation() -> None:
    """Kills: warning and writing a dataset that can never be described."""
    with pytest.raises(ValueError, match=r"Dataset config 'ds' has no '\[source\] problem'"):
        _build_context(config=_config(None))
