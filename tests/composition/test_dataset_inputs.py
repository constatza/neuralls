"""A dataset stage depends on the files its generation reads, each glob as its literal root."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.generation.dataset_inputs import (
    DatasetInputs,
    StrategyFiles,
    dataset_inputs,
)
from neuralls.domain.generation.plan import StrategySpec
from neuralls.domain.generation.sample_ids import FilePath, GlobPath
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    SourceConfig,
    StrategyConfig,
)
from neuralls.shared.types import GenerationStrategyKind


def _config(
    source: SourceConfig,
    strategies: tuple[StrategyConfig, ...] = (StrategyConfig(name="neutral_ones", samples=1),),
    rhs_archive_glob: str | None = None,
) -> DataConfigFile:
    """An in-memory dataset config; its paths are only classified, never opened."""
    return DataConfigFile(
        id="ds",
        source=source,
        generation=GenerationConfig(strategy=list(strategies), rhs_archive_glob=rhs_archive_glob),
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(
            _config(
                SourceConfig(
                    matrix_path="raw/a.mtx",
                    parameters_paths=("raw/params/*/theta.txt",),
                    solution_path="raw/x.npy",
                    rhs_path="raw/b.txt",
                )
            ),
            DatasetInputs(
                matrices=FilePath(Path("raw/a.mtx")),
                parameters=(GlobPath("raw/params/*/theta.txt"),),
                solutions=FilePath(Path("raw/x.npy")),
                rhs=FilePath(Path("raw/b.txt")),
                rhs_archive=None,
                solution_archive=None,
                strategy_files={},
            ),
            id="raw-source-files",
        ),
        pytest.param(
            _config(
                SourceConfig(matrix_path="raw/a.mtx"),
                strategies=(
                    StrategyConfig(
                        name="scaled_solutions", samples=2, solutions_glob="raw/x/*.npy"
                    ),
                    StrategyConfig(
                        name="validated_archive",
                        samples=2,
                        solutions_glob="raw/v/x*.npy",
                        rhs_glob="raw/v/b*.npy",
                    ),
                ),
            ),
            DatasetInputs(
                matrices=FilePath(Path("raw/a.mtx")),
                parameters=(),
                solutions=None,
                rhs=None,
                rhs_archive=None,
                solution_archive=None,
                strategy_files={
                    "scaled_solutions": StrategyFiles(solutions=GlobPath("raw/x/*.npy")),
                    "validated_archive": StrategyFiles(
                        solutions=GlobPath("raw/v/x*.npy"), rhs=GlobPath("raw/v/b*.npy")
                    ),
                },
            ),
            id="synthetic-strategies-read-their-own-globs",
        ),
    ],
)
def test_dataset_inputs_name_each_file_and_glob_the_generation_reads(
    config: DataConfigFile, expected: DatasetInputs
) -> None:
    assert dataset_inputs(config) == expected


def test_a_synthetic_strategy_runs_with_the_files_its_stage_declares() -> None:
    inputs = dataset_inputs(
        _config(
            SourceConfig(matrix_path="raw/a.mtx"),
            strategies=(
                StrategyConfig(name="scaled_solutions", samples=2, solutions_glob="raw/x/*.npy"),
            ),
        )
    )

    spec = StrategySpec(
        raw_name="scaled_solutions",
        kind=GenerationStrategyKind.RANDOM,
        samples=2,
        options={"scale": 2.0, "solutions_glob": "elsewhere/*.npy"},
    )

    assert inputs.with_declared_files("scaled_solutions", spec).options == {
        "scale": 2.0,
        "solutions_glob": "raw/x/*.npy",
    }
