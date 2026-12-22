"""A dataset stage depends on the files its generation reads, each glob as its literal root."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.pipeline.inputs import (
    DatasetInputs,
    StrategyFileOption,
    dataset_inputs,
)
from neuralls.composition.pipeline.rules import NonHdf5DatasetError, require_hdf5
from neuralls.domain.generation.sample_ids import FilePath, GlobPath
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    OutputConfig,
    SourceConfig,
    StrategyConfig,
)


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
            _config(SourceConfig(matrix_path="raw/families/fam/held-out/*.npz")),
            DatasetInputs(
                matrices=GlobPath("raw/families/fam/held-out/*.npz"),
                parameters=(),
                solutions=None,
                rhs=None,
                rhs_archive=None,
                solution_archive=None,
                strategy_files={},
            ),
            id="glob-under-a-family-dir",
        ),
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
                SourceConfig(
                    matrix_path="raw/a.mtx",
                    rhs_path="raw/b.txt",
                    solutions_path="raw/solutions/*.txt",
                ),
                strategies=(
                    StrategyConfig(name="rhs_archive", samples=2),
                    StrategyConfig(
                        name="solution_archive", samples=2, solutions_glob="raw/own/*.npy"
                    ),
                ),
                rhs_archive_glob="raw/rhs/*.txt",
            ),
            DatasetInputs(
                matrices=FilePath(Path("raw/a.mtx")),
                parameters=(),
                solutions=None,
                rhs=FilePath(Path("raw/b.txt")),
                rhs_archive=GlobPath("raw/rhs/*.txt"),
                solution_archive=GlobPath("raw/own/*.npy"),
                strategy_files={},
            ),
            id="archive-strategies-take-their-own-glob-else-the-fallback",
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
                    "scaled_solutions": {
                        StrategyFileOption.SOLUTIONS_GLOB: GlobPath("raw/x/*.npy")
                    },
                    "validated_archive": {
                        StrategyFileOption.SOLUTIONS_GLOB: GlobPath("raw/v/x*.npy"),
                        StrategyFileOption.RHS_GLOB: GlobPath("raw/v/b*.npy"),
                    },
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

    assert inputs.strategy_options(
        "scaled_solutions", {"scale": 2.0, "solutions_glob": "elsewhere/*.npy"}
    ) == {"scale": 2.0, "solutions_glob": "raw/x/*.npy"}


def test_a_dataset_stored_other_than_as_hdf5_is_a_render_error() -> None:
    config = DataConfigFile(
        id="ds",
        source=SourceConfig(matrix_path="raw/a.mtx"),
        output=OutputConfig(dataset_format="zarr"),
    )

    with pytest.raises(NonHdf5DatasetError) as error:
        require_hdf5(config)

    assert (error.value.dataset_id, error.value.dataset_format) == ("ds", "zarr")
